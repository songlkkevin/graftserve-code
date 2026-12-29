"""Pool checked histograms within each qscale family and export lossless counts."""

import argparse
import csv
import gzip
import io
from pathlib import Path

import numpy as np
from layout import GROUPS, LAYERS
from report import check, obj, write
from ulp_scan import (
    DATA,
    ZERO,
    absolute,
    invalid_32b,
    load_counts,
    quantiles,
    reference,
)

# Inclusive upper bounds, with separate rows for 0, 1, 2 and 3.
ENDS = [0, 1, 2, 3] + [2**k - 1 for k in range(3, 17)]


def pct(count, n):
    return round(100 * int(count) / int(n), 9) if n else ""


def describe(h):
    signed = h[:2].sum(axis=0)
    total, flip = absolute(signed), absolute(h[1])
    cdf = total.cumsum()
    n = int(cdf[-1])
    details = {
        "elements": int(h.sum()),
        "finite": n,
        "nonfinite": int(h[2].sum()),
        "zero_pct": pct(total[0], n),
        "le1_pct": pct(cdf[1], n),
        "le3_pct": pct(cdf[3], n),
        "le7_pct": pct(cdf[7], n),
        "le31_pct": pct(cdf[31], n),
        "gt127_pct": pct(n - cdf[127], n),
        "gt1023_pct": pct(n - cdf[1023], n),
        "sign_flip_pct": pct(flip.sum(), n),
        "flip_share_gt127_pct": pct(flip[128:].sum(), n - cdf[127]),
        "flip_share_gt1023_pct": pct(flip[1024:].sum(), n - cdf[1023]),
        "negative_pct": pct(signed[:ZERO].sum(), n),
        "positive_pct": pct(signed[ZERO + 1 :].sum(), n),
    }
    details.update({"abs_" + k: v for k, v in quantiles(total).items()})
    return details


def distribution(h):
    signed = h[:2].sum(axis=0)
    pos, neg = signed[ZERO:].copy(), signed[ZERO::-1].copy()
    pos[0] = neg[0] = 0
    return absolute(signed), neg, pos, absolute(h[1])


def buckets(h):
    arrays = distribution(h)
    n = arrays[0].sum()
    lo = cumulative = 0
    for hi in ENDS:
        count, neg, pos, flip = (int(x[lo : hi + 1].sum()) for x in arrays)
        cumulative += count
        yield {
            "lo": lo,
            "hi": hi,
            "count": count,
            "pct": pct(count, n),
            "cdf_pct": pct(cumulative, n),
            "negative": neg,
            "positive": pos,
            "sign_flip": flip,
        }
        lo = hi + 1
    check(cumulative == n, "bucket count")


def exact(path, models):
    # Only observed distances, once per individual FT, without pooled duplicates.
    with (
        gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text,
    ):
        out = csv.writer(text, lineterminator="\n")
        out.writerow(["model", "abs_ulp", "count", "negative", "positive", "sign_flip"])
        for name, h in models.items():
            arrays = distribution(h)
            for i in np.flatnonzero(arrays[0]):
                out.writerow([name, i, *(x[i] for x in arrays)])


def report(size, work, out):
    src = DATA / str(size)
    with (src / "capacity.csv").open() as f:
        caps = {r["model"]: r for r in csv.DictReader(f)}
    records = obj(src / "shards.json")
    check(set(caps) == set(records) - {"base"}, size)
    models, groups, bins, hist = [], [], [], {}
    pooled = {}
    reserve = None

    def add(name, status, num, counts, repo=""):
        h = sum(counts.values())
        meta = {"size": size, "model": name, "status": status, "models": num}
        models.append({**meta, **describe(h), "repo": repo})
        groups.extend({**meta, "group": g, **describe(counts[g])} for g in GROUPS)
        bins.extend({"size": size, "model": name, **r} for r in buckets(h))
        if num == 1:
            hist[name] = h

    for name, cap in caps.items():
        rows = reference(size, name)
        check(cap["repo"] == records[name]["repo"], name)
        if (size, name) == (32, "s08"):
            invalid_32b(rows)
            models.append(
                {
                    "size": 32,
                    "model": name,
                    "status": "invalid_all_nan",
                    "models": 1,
                    "elements": int(cap["elements"]),
                    "nonfinite": int(cap["elements"]),
                    "finite": 0,
                    "repo": cap["repo"],
                }
            )
            continue
        path = work / str(size) / (name + ".csv")
        counts = load_counts(path, rows)
        check(sum(x.sum() for x in counts.values()) == int(cap["elements"]), name)
        add(name, cap["status"], 1, counts, cap["repo"])
        if name == "s11":
            reserve = counts
        elif not pooled:
            pooled = {g: h.copy() for g, h in counts.items()}
        else:
            for g in GROUPS:
                pooled[g] += counts[g]

    original = set(hist) - {"s11"}
    check(len(original) == (10 if size == 14 else 9), original)
    add("original_valid", "pooled", len(original), pooled)
    if size == 32:
        check(reserve is not None, "missing 32B S11")
        add("valid_plus_s11", "pooled", 10, {g: pooled[g] + reserve[g] for g in GROUPS})
    out.mkdir(parents=True, exist_ok=True)
    write(out / "ulp_models.csv", models)
    write(out / "ulp_groups.csv", groups)
    write(out / "ulp_bins.csv", bins)
    exact(out / "ulp_hist.csv.gz", hist)
    for row in models:
        if row["status"] == "pooled":
            print(size, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", default=DATA, type=Path)
    parser.add_argument(
        "--size", choices=LAYERS, type=int, nargs="+", default=list(LAYERS)
    )
    args = parser.parse_args()
    for size in args.size:
        report(size, args.work, args.out / str(size))
