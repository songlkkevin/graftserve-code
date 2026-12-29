"""Spatial statistics of small BF16 base weights, in the original [out, in] layout."""

import argparse
import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from layout import GROUPS, LAYERS
from report import check, obj

RESULTS = Path(__file__).resolve().parents[3] / "results"
PARTS = tuple(p for group in GROUPS.values() for p in group)
DEPTH = {8: 36, **LAYERS}
CUTS = (-10, -12, -14)
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
TILES = ((1, 2), (1, 32), (32, 1), (16, 16), (16, 32))


def count(bits):
    return int(np.bitwise_count(bits).sum())


def along_row(words, lag):
    # Bit c in the result represents the value lag columns to the right of c.
    # Do not carry across row boundaries.
    if lag >= 64:
        check(lag % 64 == 0, lag)
        return words[:, lag // 64 :]
    shifted = words >> lag
    shifted[:, :-1] |= words[:, 1:] << (64 - lag)
    return shifted


def measure(mask):
    n, d = mask.shape
    check(
        mask.dtype == bool and n % 32 == d % 64 == 0 and min(n, d) > max(LAGS),
        mask.shape,
    )
    w = np.packbits(mask, axis=1, bitorder="little").view("<u8")
    h32 = np.bitwise_count(w.view("<u4"))
    v32 = mask.reshape(n // 32, 32, d).sum(axis=1, dtype=np.uint8)
    rows = h32.sum(axis=1, dtype=np.int64)
    cols = v32.sum(axis=0, dtype=np.int64)
    s = int(rows.sum())
    check(s == cols.sum(), "small count")
    data = {"shape": (n, d), "small": s}
    for axis, line, other in (("h", rows, cols), ("v", cols, rows)):
        # Retain channel-density controls and the number of small endpoints
        # for each distance. A channel is a row for h and a column for v.
        data[axis + "_within"] = int(line @ (line - 1))
        data[axis + "_top"] = int(np.sort(line)[-((len(line) + 9) // 10) :].sum())
        data[axis + "_anchors"] = [
            2 * s - int(other[:k].sum() + other[-k:].sum()) for k in LAGS
        ]
    data["v_pairs"] = [count(w[:-k] & w[k:]) for k in LAGS]
    data["h_pairs"] = [count(w[:, : d // 64 - k // 64] & along_row(w, k)) for k in LAGS]
    right = along_row(w, 1)
    both = count(w & right & np.uint64(0x5555555555555555))
    data["1x2"] = [n * d // 2 - s + both, s - 2 * both, both]
    near = right | (w << 1)
    near[:, 1:] |= w[:, :-1] >> 63
    near[1:] |= w[:-1]
    near[:-1] |= w[1:]
    data["isolated"] = count(w & ~near)
    data["1x32"] = np.bincount(h32.ravel(), minlength=33)
    data["32x1"] = np.bincount(v32.ravel(), minlength=33)
    for b, c in ((16, np.bitwise_count(w.view("<u2"))), (32, h32)):
        hits = c.reshape(n // 16, 16, d // b).sum(axis=1, dtype=np.uint16)
        data[f"16x{b}"] = np.bincount(hits.ravel(), minlength=16 * b + 1)
    for a, b in TILES:
        hist = data[f"{a}x{b}"]
        check(sum(hist) * a * b == n * d and np.arange(a * b + 1) @ hist == s, (a, b))
    return data


def load_base(size):
    """Use the same pinned shards and matrix order as the ULP experiments."""
    from stream import BASE, CACHE, digest

    if size == 8:
        import survey_io

        spec = obj(RESULTS / "q8_survey/models.json")["base"]
        folder = survey_io.OLD / "qwen3"
        # Read an existing cache without changing its contents.
        for name, meta in spec["shards"].items():
            path = folder / name
            check(path.stat().st_size == meta["size"], path)
            check(digest(path) == meta["sha256"], path)
        a = survey_io.load(folder, spec["shards"])
        return {
            f"{i}.{p}": a[k]
            for i in range(DEPTH[size])
            for group, ps in GROUPS.items()
            for p, k in zip(ps, survey_io.keys(i, group))
        }

    from scan import tensors

    path = RESULTS / "qscale" / str(size)
    spec = obj(path / "shards.json")["base"]
    folder = CACHE / str(size) / "base"
    check((spec["repo"], spec["revision"]) == BASE[size], size)
    check(obj(folder / "spec.json") == spec, size)
    a = tensors(size, folder)
    with (path / "matrices.csv").open() as f:
        expected = {
            (int(r["layer"]), r["group"]): r["root_sha256"]
            for r in csv.DictReader(f)
            if r["model"] == "s01"
        }
    check(len(expected) == DEPTH[size] * len(GROUPS), size)
    for (i, g), sha in expected.items():
        h = hashlib.sha256()
        for p in GROUPS[g]:
            h.update(a[f"{i}.{p}"])
        check(h.hexdigest() == sha, (size, i, g))
    return a


def check_totals(size, arrays):
    # The previous survey covers the same base once for each FT. Use one copy.
    p = (
        RESULTS / "q8_survey/exponents.csv"
        if size == 8
        else RESULTS / "qscale" / str(size) / "ulp_exponents.csv"
    )
    with p.open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "s01"]
    check(len(arrays["shape"]) == DEPTH[size] * len(PARTS), size)
    total = sum(int(r["elements"]) for r in rows)
    for i, cut in enumerate(CUTS):
        expected = sum(
            int(r["elements"]) for r in rows if int(r["base_exponent"]) < 127 + cut
        )
        check(arrays["shape"][:, i].prod(axis=-1).sum() == total, size)
        check(arrays["small"][:, i].sum() == expected, (size, cut, expected))


def scan(size, output, workers):
    from stream import log

    log("checking base", size)
    a = load_base(size)
    order = [f"{i}.{p}" for i in range(DEPTH[size]) for p in PARTS]
    check(set(a) == set(order), size)
    log("verified base", size, len(a))

    def run(k):
        mag = a[k] & 0x7FFF
        check(mag.max() < 0x7F80, k)
        return [measure(mag < ((127 + cut) << 7)) for cut in CUTS]

    items = []
    with ThreadPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(run, order), 1):
            items.append(result)
            if i % (4 * len(PARTS)) == 0 or i == len(order):
                log("scanned", size, i, len(order))
    arrays = {
        k: np.asarray([[x[k] for x in row] for row in items], dtype=np.int64)
        for k in items[0][0]
    }
    arrays.update(order=order, cuts=CUTS, lags=LAGS)
    check_totals(size, arrays)
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / f"{size}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(output / f"{size}.npz")
    log("COMPLETE", size, arrays["small"].sum(axis=0).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("size", type=int, choices=DEPTH)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=int(os.getenv("SCAN_THREADS", "6")))
    args = ap.parse_args()
    scan(args.size, args.output, args.workers)
