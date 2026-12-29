"""Run frozen C on every dense projection. Keep only checked matrix records."""

import csv
import ctypes as ct
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from grades import TierCodec

from layout import GROUPS, LAYERS, matrix, shape, specialization
from stream import BASE, CACHE, ROOT, fetch, log


class Codec(TierCodec):
    name = "abc"
    fields = (
        "width",
        "shorts",
        "literals",
        "heavy",
        "peak",
        "more",
        "blocks",
        "max_short",
    )


def tensors(size, dest):
    spec = json.loads((dest / "spec.json").read_text())
    if not (dest / "ready").is_file():
        raise RuntimeError("incomplete cache")
    keys = {}
    for fn in spec["shards"]:
        path = dest / fn
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n < 32 << 20:
                raise ValueError(n)
            header = json.loads(f.read(n))
        for k, v in header.items():
            m = re.fullmatch(
                r"model\.layers\.(\d+)\.(self_attn|mlp)\.(q|k|v|o|gate|up|down)_proj\.weight",
                k,
            )
            if not m:
                continue
            layer, part = int(m[1]), m[3]
            key = f"{layer}.{part}"
            a, b = v["data_offsets"]
            dims = shape(size, part)
            if (
                not 0 <= layer < LAYERS[size]
                or tuple(v["shape"]) != dims
                or key in keys
                or v["dtype"] != "BF16"
                or a < 0
                or b - a != math.prod(dims) * 2
                or b + n + 8 > path.stat().st_size
            ):
                raise ValueError((key, v))
            keys[key] = np.memmap(
                path, mode="r", offset=8 + n + a, dtype="<u2", shape=dims
            )
    expected = {
        f"{i}.{p}" for i in range(LAYERS[size]) for ps in GROUPS.values() for p in ps
    }
    if set(keys) != expected:
        raise ValueError(expected.symmetric_difference(keys))
    return keys


def sha(x):
    return hashlib.sha256(x).hexdigest()


def survey(size, name, a, b, filename):
    codec = Codec(ROOT / "scan.so")
    measure = codec.lib.measure
    measure.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p]
    measure.restype = ct.c_int

    def run(job):
        i, g = job
        root, target = matrix(a, i, g), matrix(b, i, g)
        stream, stats = codec.pack(root, target)
        if not np.array_equal(codec.unpack(root, stream), target):
            raise ValueError(("failed round trip", i, g))
        ulp = np.zeros(6, dtype=np.uint64)
        if measure(root.ctypes.data, target.ctypes.data, target.size, ulp.ctypes.data):
            raise ValueError("ULP scan failed")
        return dict(
            size=size,
            model=name,
            layer=i,
            group=g,
            elements=target.size,
            delta_bytes=stream.nbytes,
            tag=specialization(stats),
            **dict(zip(codec.fields, map(int, stats))),
            **dict(
                zip(
                    ("changed", "ulp_p50", "ulp_p90", "ulp_p99", "ulp_p999", "ulp_max"),
                    map(int, ulp),
                )
            ),
            root_sha256=sha(root),
            target_sha256=sha(target),
            delta_sha256=sha(stream),
        )

    jobs = [(i, g) for i in range(LAYERS[size]) for g in GROUPS]
    tmp = filename.with_suffix(".tmp")
    count = nbytes = 0
    with (
        tmp.open("w") as f,
        ThreadPoolExecutor(int(os.getenv("SCAN_THREADS", "14"))) as pool,
    ):
        for j, row in enumerate(pool.map(run, jobs), 1):
            if j == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            count += row["elements"]
            nbytes += row["delta_bytes"]
            if j % 16 == 0:
                f.flush()
                log(name, j, len(jobs), round(8 * nbytes / count, 6), "bpw")
        f.flush()
        os.fsync(f.fileno())
    if j != len(jobs):
        raise RuntimeError("incomplete")
    validate(size, name, tmp)
    tmp.replace(filename)
    log("done", size, name, count, nbytes, round(8 * nbytes / count, 8))


def checkpoint(size, name, repo, revision, pid=None):
    # Allow an independently launched prefetch to finish first.
    d = CACHE / str(size) / name
    while pid and not (d / "ready").exists():
        p = Path(f"/proc/{pid}/cmdline")
        try:
            active = b"stream.py" in p.read_bytes()
        except FileNotFoundError:
            active = False
        if not active:
            break
        time.sleep(5)
    for i in range(3):
        try:
            return fetch(size, name, repo, revision, int(os.getenv("WORKERS", "16")))
        except Exception:
            if i == 2:
                raise
            traceback.print_exc()
            time.sleep(40)


def release(size, name):
    path = CACHE / str(size) / name
    if (
        not re.fullmatch(r"s\d\d", name)
        or path.resolve() != path
        or not (ROOT / str(size) / (name + ".csv")).is_file()
        or not (path / "ready").is_file()
        or (path / "spec.json").read_bytes()
        != (ROOT / str(size) / (name + ".json")).read_bytes()
    ):
        raise ValueError("unsafe scratch release")
    shutil.rmtree(path)


def validate(size, name, filename):
    keys = {(i, g) for i in range(LAYERS[size]) for g in GROUPS}
    with filename.open() as f:
        for row in csv.DictReader(f):
            i, g = int(row["layer"]), row["group"]
            keys.remove((i, g))
            expected = sum(math.prod(shape(size, p)) for p in GROUPS[g])
            if (
                row["model"] != name
                or int(row["size"]) != size
                or int(row["elements"]) != expected
                or int(row["blocks"]) * 512 != expected
                or int(row["delta_bytes"]) <= 0
                or int(row["delta_bytes"]) % 128
                or not all(
                    re.fullmatch("[a-f0-9]{64}", row[x + "_sha256"])
                    for x in ("root", "target", "delta")
                )
            ):
                raise ValueError(("bad scan row", i, g))
    if keys:
        raise ValueError(("incomplete scan", filename))


def main(size, pids):
    with (ROOT / str(size) / "scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(size, pids)


def run(size, pids):
    folder = ROOT / str(size)
    models = json.loads((folder / "models.json").read_text())
    if [m["id"] for m in models] != [f"s{i:02}" for i in range(1, 11)]:
        raise ValueError("sample frame")
    base = tensors(size, checkpoint(size, "base", *BASE[size], pids.get("base")))
    for m in models:
        name = m["id"]
        filename = folder / (name + ".csv")
        if not filename.exists():
            start = time.monotonic()
            dest = checkpoint(size, name, m["repo"], m["revision"], pids.get(name))
            log("encoding", name)
            survey(size, name, base, tensors(size, dest), filename)
            log("elapsed", name, int(time.monotonic() - start))
        validate(size, name, filename)
        record = json.loads((folder / (name + ".json")).read_text())
        for k in ("repo", "revision", "shards"):
            if k in m and record[k] != m[k]:
                raise ValueError((name, k))
        if (CACHE / str(size) / name).exists():
            release(size, name)
    log("COMPLETE", size)


if __name__ == "__main__":
    main(int(sys.argv[1]), dict(zip(("base", "s01"), map(int, sys.argv[2:]))))
