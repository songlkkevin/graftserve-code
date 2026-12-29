"""Fetch only the frozen BF16 safetensors, verifying all shas and shapes on sgpu03."""

import hashlib
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from survey_io import OLD, ROOT, load

CHUNK = 64 * 1024 * 1024
tls = threading.local()
print_lock = threading.Lock()


def log(*args):
    with print_lock:
        print(time.strftime("%H:%M:%S"), *args, flush=True)


def checksum(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(8 << 20), b""):
            h.update(x)
    return h.hexdigest()


def verify(folder, spec):
    for f, o in spec["shards"].items():
        if not re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f):
            raise ValueError("Invalid name")
        if (folder / f).stat().st_size != o["size"] or checksum(folder / f) != o["sha256"]:
            raise ValueError(("Hash mismatch", folder, f))
    d = load(folder, spec["shards"])
    assert len(d) == 399 and sum(t.size for t in d.values()) == 8190735360


def piece(it):
    url, path, size, start, marker = it
    end = min(start + CHUNK, size) - 1
    if marker.is_file():
        return 0
    if not hasattr(tls, "session"):
        tls.session = requests.Session()
    for j in range(10):
        try:
            hdr = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with tls.session.get(
                url,
                params={"range_start": start, "try": j},
                headers=hdr,
                timeout=(15, 80),
                stream=True,
            ) as res:
                if (
                    res.status_code != 206
                    or res.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                ):
                    raise IOError(f"HTTP {res.status_code} {res.headers.get('Content-Range')}")
                with path.open("r+b", buffering=0) as out:
                    out.seek(start)
                    for z in res.iter_content(1 << 20):
                        if out.tell() + len(z) > end + 1:
                            raise IOError("oversized response")
                        out.write(z)
                    if out.tell() != end + 1:
                        raise IOError("truncation")
            marker.touch()
            return end + 1 - start
        except (requests.RequestException, OSError) as e:
            if j in (0, 3, 6, 9):
                log("retry", path.parent.name, path.name, start, j, type(e).__name__, str(e)[:28])
            if j == 9:
                raise RuntimeError((path, start))
            time.sleep(min(30, 2**j) + random.random())


def jobs(name, spec):
    folder = ROOT / "work" / name
    folder.mkdir(exist_ok=True, parents=True)
    for f, o in spec["shards"].items():
        assert re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f)
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{f}"
        path = folder / f
        mark = folder / (f + "." + o["sha256"] + ".parts")
        mark.mkdir(exist_ok=True)
        if not path.exists():
            if shutil.disk_usage(folder).free < o["size"] + (50 << 30):
                raise OSError("Disk space")
            with path.open("xb") as out:
                out.truncate(o["size"])
        if path.stat().st_size != o["size"]:
            raise OSError(path)
        for j in range(0, o["size"], CHUNK):
            yield url, path, o["size"], j, mark / str(j)


def check(name, spec, folder):
    verify(folder, spec)
    dst = ROOT / "ready" / (name + ".json")
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(spec, indent=2))
    tmp.replace(dst)
    log("ready", name, spec["repo"])


def run(names, threads=20):
    (ROOT / "ready").mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as cpu, ThreadPoolExecutor(threads) as pool:
        checks = []
        if (ROOT / "official.json").is_file() and not (ROOT / "ready/base.json").exists():
            checks.append(
                cpu.submit(
                    check, "base", json.loads((ROOT / "official.json").read_text()), OLD / "qwen3"
                )
            )
        for name in names:
            if (ROOT / "ready" / (name + ".json")).exists():
                continue
            assert re.fullmatch("s[0-9]{2}", name)
            spec = json.loads((ROOT / "metadata" / ("a" + name[1:] + "_1.json")).read_text())
            t = time.monotonic()
            tasks = [pool.submit(piece, j) for j in jobs(name, spec)]
            log("start", name, spec["repo"], len(tasks))
            n = 0
            for i, f in enumerate(as_completed(tasks), 1):
                n += f.result()
                if i % 32 == 0 or i == len(tasks):
                    log(
                        name,
                        i,
                        len(tasks),
                        round(n / 1e9, 2),
                        "GB",
                        round(n / 1e6 / (time.monotonic() - t), 2),
                        "MB/s",
                    )
            checks.append(cpu.submit(check, name, spec, ROOT / "work" / name))
        for f in checks:
            f.result()


if __name__ == "__main__":
    run(sys.argv[1:] or [f"s{i:02d}" for i in range(1, 11)], int(os.environ.get("WORKERS", 20)))
