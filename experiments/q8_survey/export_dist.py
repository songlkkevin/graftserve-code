"""Export sparse absolute ULP counts from the 8B survey's per-matrix NPZs."""

import csv
import gzip
import io
import sys
from pathlib import Path

import numpy as np


def collect(folder):
    groups = ("qkv", "o", "gate_up", "down")
    with (folder / "out/ulp_matrices.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (f"s{m:02}", i, g) for m in range(1, 11) for i in range(36) for g in groups
    }
    totals = {}
    for r in rows:
        model, layer, group = r["model"], int(r["layer"]), r["group"]
        expected.remove((model, layer, group))
        path = folder / model / f"{layer:02}_{group}.npz"
        with np.load(path, allow_pickle=False) as f:
            h = f["dist"].astype(np.int64)
        if h.shape != (65536,) or h.min() < 0 or h.sum() != int(r["elements"]):
            raise ValueError(path)
        cdf = h.cumsum()
        if h[0] != int(r["zero"]) or any(
            cdf[-1] - cdf[int(k[2:])] != int(v)
            for k, v in r.items()
            if k.startswith("gt") and k[2:].isdigit()
        ):
            raise ValueError(path)
        if model not in totals:
            totals[model] = np.zeros_like(h)
        totals[model] += h
    if expected:
        raise ValueError("missing 8B projections")
    return totals


if __name__ == "__main__":
    counts = collect(Path(sys.argv[1]))
    with (
        gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="ascii", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "abs_ulp", "count"])
        for name, h in sorted(counts.items()):
            writer.writerows((name, k, h[k]) for k in np.flatnonzero(h))
