"""Measure BF16 XOR tails and account for three C4 layouts on 16x16 tiles.

Compile xor.cpp as directed there. Run "python3 xor_scan.py s01 s02 ...".
Each ID is self-contained. Combine completed runs with "--merge s01 s02 ...".
Frequencies and rates use all weights. Histograms have integer bin counts.
Byte accounting does not claim that a GPU decoder or packed streams were tested.
"""
import argparse
import csv
import ctypes
from pathlib import Path

import numpy as np


METHODS = ("xor", "rank", "ctx")
EVENTS = ("sign", "exp", "hi8", "xor_raw", "rank_raw", "ctx_raw")
GROUPS = ("qkv", "o", "gate_up", "down")
FILES = ("matrix", "summary", "hist", "tiles")
SYMBOLS = np.arange(65536, dtype=np.uint16)
POP = np.array([int(i).bit_count() for i in range(65536)])
WIDTH = np.array([int(i).bit_length() for i in range(65536)])
FLIPS = ((SYMBOLS[:, None] >> np.arange(16, dtype=np.uint16)) & 1).astype(np.int64)
GRAY = POP[SYMBOLS ^ (SYMBOLS >> 1)]


def load_scanner():
    scanner = ctypes.CDLL(str(Path(__file__).with_name("xor.so"))).xor_stats
    inputs = np.ctypeslib.ndpointer("<u2", ndim=2, flags="C_CONTIGUOUS")
    output = np.ctypeslib.ndpointer("<u8", flags="C_CONTIGUOUS")
    scanner.argtypes = (inputs, inputs, ctypes.c_int, ctypes.c_int, output, output, output)
    scanner.restype = ctypes.c_int
    return scanner


def measure(scanner, a, b):
    hist = np.zeros(65536, dtype="<u8")
    tiles = np.zeros((2, len(EVENTS), 513), dtype="<u8")
    coding = np.zeros((len(METHODS), 3), dtype="<u8")
    if a.shape != b.shape or scanner(a, b, *a.shape, hist, tiles, coding):
        raise ValueError(f"Unsupported matrices {a.shape} and {b.shape}")
    return hist.view(np.int64), tiles.view(np.int64), coding.view(np.int64)


def quantiles(hist):
    # Inverse empirical CDF, including unmodified weights/empty tiles.
    cdf = hist.cumsum()
    return np.searchsorted(cdf, (cdf[-1] * np.array([500, 950, 990, 999]) + 999) // 1000)


def describe(row, hist, tiles, sizes):
    n = row["elements"]
    if hist.sum() != n or not np.all(tiles.sum(axis=2) == [[n // 256], [n // 512]]):
        raise ValueError(f"Coverage failed for {row}")
    sums = tiles @ np.arange(513)
    if (not np.array_equal(sums[0], sums[1]) or
            list(sums[0, :3]) != [hist[32768:].sum(), hist[(SYMBOLS & 0x7f80) != 0].sum(),
                                  hist[256:].sum()]):
        raise ValueError(f"Tail accounting failed for {row}")
    row.update(zero=hist[0], sign=sums[0, 0], exp=sums[0, 1], hi8=sums[0, 2],
               mantissa_only=hist[1:128].sum(), low4_only=hist[1:16].sum(),
               pop_mean=(hist @ POP) / n, gray_pop_mean=(hist @ GRAY) / n)
    hists = {"xor_width": np.bincount(WIDTH, hist).astype(np.int64),
             "pop": np.bincount(POP, hist).astype(np.int64), "bit_flip": hist @ FLIPS}
    for metric, h in [("xor", hist), ("pop", hists["pop"])]:
        for q, x in zip(("p50", "p95", "p99", "p999"), quantiles(h)):
            row[f"{metric}_{q}"] = x
    for k, method in enumerate(METHODS):
        row[f"{method}_raw"] = sums[0, 3 + k]
        row[f"{method}_bytes"] = sizes[k]
        row[f"{method}_bpw"] = 8 * sizes[k] / n
    for label, counts in zip(("16x16", "16x32"), tiles):
        for event, h in zip(EVENTS, counts):
            key = f"{event}_{label}"
            row[key + "_empty"] = h[0]
            row[key + "_gt32"] = h[33:].sum()
            row[key + "_p99"] = quantiles(h)[2]
            row[key + "_max"] = np.flatnonzero(h)[-1]
    return hists


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


def scan(model, root):
    from survey_io import pairs

    scanner = load_scanner()
    matrices, summary, bins, tails = [], [], [], []
    totals = {g: (np.zeros(65536, dtype=np.int64), np.zeros((2, len(EVENTS), 513), dtype=np.int64),
                  np.zeros(3, dtype=np.int64)) for g in (*GROUPS, "all")}
    seen = set()
    for name, layer, group, a, b in pairs(model):
        if (layer, group) in seen:
            raise ValueError(f"Duplicate {model} {name} {layer} {group}")
        seen.add((layer, group))
        hist, tiles, coding = measure(scanner, a, b)
        row = dict(model=model, layer=layer, group=group, elements=a.size)
        describe(row, hist, tiles, coding[:, 2])
        for method, (u, v, _) in zip(METHODS, coding):
            row[f"{method}_u"], row[f"{method}_v"] = u, v
        matrices.append(row)
        for g in (group, "all"):
            h, t, s = totals[g]
            h += hist
            t += tiles
            s += coding[:, 2]
        if len(seen) % 24 == 0:
            print(model, len(seen), "matrices", flush=True)
    if seen != {(layer, g) for layer in range(36) for g in GROUPS}:
        raise ValueError(f"Missing or unexpected projections for {model}")
    for g, (h, t, s) in totals.items():
        row = dict(model=model, group=g, elements=int(h.sum()))
        hists = describe(row, h, t, s)
        summary.append(row)
        for metric, counts in hists.items():
            for i, number in enumerate(counts):
                bins.append(dict(model=model, group=g, metric=metric, bin=i, elements=number))
        for shape, counts in zip(("16x16", "16x32"), t):
            for event, th in zip(EVENTS, counts):
                for i in np.flatnonzero(th):
                    tails.append(dict(model=model, group=g, shape=shape, event=event, count=i, tiles=th[i]))
    path = root / model
    path.mkdir(parents=True, exist_ok=True)
    for key, data in zip(FILES, (matrices, summary, bins, tails)):
        save(path / f"xor_{key}.csv", data)
    print(model, row["elements"], *(f"{m}={row[m + '_bpw']:.4f}" for m in METHODS), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--merge", action="store_true", help="Merge completed model subdirectories")
    args = p.parse_args()
    if len(set(args.models)) != len(args.models):
        p.error("Duplicate model ID")
    if not args.merge:
        for model in args.models:
            scan(model, args.out)
    else:
        for key in FILES:
            file = f"xor_{key}.csv"
            rows = []
            for model in args.models:
                with (args.out / model / file).open(newline="") as f:
                    rows.extend(csv.DictReader(f))
            save(args.out / file, rows)


if __name__ == "__main__":
    main()
