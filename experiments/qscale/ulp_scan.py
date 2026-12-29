"""Build exact BF16 histograms against the frozen qscale reference weights."""

import argparse
import csv
import ctypes as ct
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from layout import GROUPS, LAYERS, matrix
from report import check, nan_digest

DATA = Path(__file__).resolve().parents[3] / "results" / "qscale"
ZERO = 65535
SHAPE = (3, 2 * ZERO + 1)  # same sign, sign change, non-finite
MAGNITUDE = (32768, 2, 17, 2)  # abs(base), sign flip, distance bits, count/sum
QUANTILES = {"p50": 500, "p90": 900, "p95": 950, "p99": 990, "p999": 999, "max": 1000}


def absolute(signed):
    result = signed[ZERO:].copy()
    result[1:] += signed[ZERO - 1 :: -1]
    return result


def quantiles(hist):
    cdf = hist.cumsum(dtype=np.int64)
    n = int(cdf[-1])
    check(n > 0, "no observations")
    return {
        k: int(cdf.searchsorted((n * p + 999) // 1000)) for k, p in QUANTILES.items()
    }


def counter(library, *, by_magnitude=False):
    lib = ct.CDLL(str(library))
    fn = lib.magnitude if by_magnitude else lib.histogram
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p]
    fn.restype = ct.c_int

    def count(a, b):
        check(a.shape == b.shape, "incompatible shapes")
        for x in (a, b):
            check(x.dtype == "<u2" and x.flags.c_contiguous, "expected BF16 bits")
        out = (
            np.empty(MAGNITUDE, np.int64)
            if by_magnitude
            else np.empty(SHAPE, np.uint32)
        )
        check(not fn(a.ctypes.data, b.ctypes.data, a.size, out.ctypes.data), a.size)
        if not by_magnitude:
            check(out.sum() == a.size, "histogram total")
        return out

    return count


def reference(size, name):
    with (DATA / str(size) / "matrices.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == name]
    keys = {(int(r["layer"]), r["group"]) for r in rows}
    check(
        len(rows) == len(keys)
        and keys == {(i, g) for i in range(LAYERS[size]) for g in GROUPS},
        (size, name),
    )
    return rows


def invalid_32b(rows):
    # The prior run fingerprinted the complete target bytes, not sampled values.
    for r in rows:
        check(r["size"] == "32" and r["model"] == "s08", r["model"])
        check(r["target_sha256"] == nan_digest(int(r["elements"])), r["layer"])


def check_magnitude(table, hist):
    # Independent reduction from the signed, unit-resolution histogram.
    offsets = [0, *(1 << k for k in range(16))]
    for flip in (0, 1):
        h = absolute(hist[flip].astype(np.int64))
        expected = np.stack((h, h * np.arange(len(h))), axis=-1)
        check(
            np.array_equal(table[flip], np.add.reduceat(expected, offsets, axis=0)),
            ("magnitude marginal", flip),
        )


def scan_one(rows, base, target, count, path, magnitude=None):
    def run(r):
        i, g = int(r["layer"]), r["group"]
        a, b = matrix(base, i, g), matrix(target, i, g)
        for key, x in (("root", a), ("target", b)):
            check(hashlib.sha256(x).hexdigest() == r[key + "_sha256"], (key, i, g))
        hist = count(a, b)
        # The old scan counted even non-finite bit patterns. Audit like for like.
        raw = absolute(hist.sum(axis=0, dtype=np.int64))
        audit = {"elements": a.size, "changed": a.size - int(raw[0])}
        for key, value in quantiles(raw).items():
            if key != "p95":
                audit["ulp_" + key] = value
        check(all(int(r[k]) == v for k, v in audit.items()), (i, g, audit))
        joint = magnitude(a, b) if magnitude else None
        return (
            hist,
            joint,
            dict(
                layer=i,
                group=g,
                **audit,
                sign_flip=int(hist[1].sum()),
                nonfinite=int(hist[2].sum()),
            ),
        )

    totals = {g: np.zeros(SHAPE, np.int64) for g in GROUPS}
    if magnitude:
        # Also keep a smaller exponent table per matrix, in matrices.csv order.
        totals["by_base"] = np.zeros(MAGNITUDE, np.int64)
        totals["by_matrix"] = np.empty((len(rows), 256, *MAGNITUDE[1:]), np.int64)
    tmp = path.with_suffix(".tmp")
    with (
        ThreadPoolExecutor(int(os.getenv("SCAN_THREADS", "8"))) as pool,
        tmp.open("w") as out,
    ):
        for j, (hist, joint, row) in enumerate(pool.map(run, rows)):
            totals[row["group"]] += hist
            if joint is not None:
                exps = joint.reshape(256, 128, *MAGNITUDE[1:]).sum(axis=1)
                check_magnitude(exps.sum(axis=0), hist)
                totals["by_matrix"][j] = exps
                totals["by_base"] += joint
            if not j:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    archive = path.with_suffix(".tmp.npz")
    np.savez_compressed(archive, **totals)
    archive.replace(path.with_suffix(".npz"))
    tmp.replace(path)


def load_counts(path, rows):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        result = {g: data[g] for g in GROUPS}
    with path.open() as f:
        audit = list(csv.DictReader(f))
    check(len(audit) == len(rows), path)
    for seen, expected in zip(audit, rows):
        check(all(seen[k] == expected[k] for k in seen if k in expected), path)
    for g, h in result.items():
        group = [r for r in audit if r["group"] == g]
        check(h.shape == SHAPE and h.dtype == np.int64 and h.min() >= 0, path)
        for key, actual in (
            ("elements", h.sum()),
            ("changed", h.sum() - h[:, ZERO].sum()),
            ("sign_flip", h[1].sum()),
            ("nonfinite", h[2].sum()),
        ):
            check(actual == sum(int(r[key]) for r in group), (path, g, key))
    return result


def load_magnitude(path, rows):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        joint, matrices = data["by_base"], data["by_matrix"]
        check(
            joint.shape == MAGNITUDE and joint.dtype == np.int64 and joint.min() >= 0,
            path,
        )
        check(matrices.shape == (len(rows), 256, *MAGNITUDE[1:]), path)
        check(
            np.array_equal(
                joint.reshape(256, 128, *MAGNITUDE[1:]).sum(axis=1),
                matrices.sum(axis=0),
            ),
            path,
        )
        check_magnitude(joint.sum(axis=0), sum(data[g] for g in GROUPS))
    return joint, matrices


def run(size, base_pid, first_pid, by_magnitude=False):
    from scan import checkpoint, release, tensors
    from stream import BASE, CACHE, ROOT, log, save

    folder = ROOT / str(size)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "scan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = json.loads((DATA / str(size) / "shards.json").read_text())
        check(
            (records["base"]["repo"], records["base"]["revision"]) == BASE[size], size
        )
        for name, rec in records.items():
            path = folder / (name + ".json")
            if path.exists():
                check(json.loads(path.read_text()) == rec, path)
            else:
                save(path, rec)
        count = counter(ROOT / "ulp.so")
        magnitude = (
            counter(ROOT / "ulp.so", by_magnitude=True) if by_magnitude else None
        )
        base = None
        for name, rec in records.items():
            if name == "base":
                continue
            rows = reference(size, name)
            if (size, name) == (32, "s08"):
                invalid_32b(rows)
                log("all NaN confirmed from archived hashes", size, name, len(rows))
                continue
            path = folder / (name + ".csv")
            if not path.exists():
                if base is None:
                    base = tensors(
                        size, checkpoint(size, "base", *BASE[size], base_pid)
                    )
                dest = checkpoint(
                    size,
                    name,
                    rec["repo"],
                    rec["revision"],
                    first_pid if name == "s01" else None,
                )
                log("scan", size, name)
                scan_one(rows, base, tensors(size, dest), count, path, magnitude)
            totals = sum(load_counts(path, rows).values())
            if by_magnitude:
                joint, _ = load_magnitude(path, rows)
                small = (127 - 10) << 7  # BF16 bits of 2^-10, strict cutoff
                tail = joint[:, :, 8:, 0].sum(axis=(1, 2))
                log(
                    "base magnitude",
                    size,
                    name,
                    "small",
                    joint[:small, ..., 0].sum(),
                    "gt127",
                    tail.sum(),
                    "small_gt127",
                    tail[:small].sum(),
                )
            log(
                "verified ULP",
                size,
                name,
                len(rows),
                totals.sum(),
                "nonfinite",
                totals[2].sum(),
                quantiles(absolute(totals[:2].sum(axis=0))),
            )
            if (CACHE / str(size) / name).exists():
                release(size, name)
        log("COMPLETE", size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=LAYERS)
    parser.add_argument("--base-pid", type=int)
    parser.add_argument("--first-pid", type=int)
    parser.add_argument("--by-magnitude", action="store_true")
    run(**vars(parser.parse_args()))
