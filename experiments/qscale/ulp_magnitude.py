"""Relate large ordered BF16 distances to the magnitude of the reference."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from report import check, write
from ulp_report import distribution, pct
from ulp_scan import DATA, load_counts, load_magnitude, reference

SMALL = (127 - 10) << 7  # BF16 encoding of +2^-10. The comparison is strict.
FINITE = 255 << 7
MAG = (np.arange(FINITE + 1, dtype="<u4") << 16).view("<f4")


def vectors(h):
    """One row per absolute BF16 reference value or per exponent."""
    return {
        "elements": h[..., 0].sum(axis=(1, 2)),
        "zero": h[:, :, 0, 0].sum(axis=1),
        "ulp_gt7": h[:, :, 4:, 0].sum(axis=(1, 2)),
        "ulp_gt31": h[:, :, 6:, 0].sum(axis=(1, 2)),
        "ulp_gt127": h[:, :, 8:, 0].sum(axis=(1, 2)),
        "ulp_gt1023": h[:, :, 11:, 0].sum(axis=(1, 2)),
        "sign": h[:, 1, :, 0].sum(axis=1),
        "ulp_gt127_sign": h[:, 1, 8:, 0].sum(axis=1),
        "ulp_gt127_same_sign": h[:, 0, 8:, 0].sum(axis=1),
        "ulp_sum": h[..., 1].sum(axis=(1, 2)),
        "ulp_gt127_sum": h[:, :, 8:, 1].sum(axis=(1, 2)),
    }


def summary(v, cut=SMALL):
    n = int(v["elements"].sum())
    small = int(v["elements"][:cut].sum())
    tail = int(v["ulp_gt127"].sum())
    hits = int(v["ulp_gt127"][:cut].sum())
    check(0 < small < n and tail > 0, "empty population")
    row = {
        "elements": n,
        "small": small,
        "gt127": tail,
        "small_gt127": hits,
        "small_pct": pct(small, n),
        "gt127_pct": pct(tail, n),
        "coverage_gt127_pct": pct(hits, tail),
        "gt127_given_small_pct": pct(hits, small),
        "gt127_given_rest_pct": pct(tail - hits, n - small),
        "enrichment": round((hits / tail) / (small / n), 6),
    }
    for k in (
        "ulp_gt7",
        "ulp_gt31",
        "ulp_gt1023",
        "ulp_gt127_sign",
        "ulp_gt127_same_sign",
        "ulp_sum",
        "ulp_gt127_sum",
    ):
        row[f"coverage_{k}_pct"] = pct(v[k][:cut].sum(), v[k].sum())
    cdf = v["ulp_gt127"].cumsum()
    for q in (10, 50, 90, 95, 99):
        i = int(cdf.searchsorted((q * tail + 99) // 100))
        row[f"abs_base_given_gt127_p{q}"] = float(MAG[i])
        # Tied BF16 magnitudes are always selected together.
        row[f"weights_through_p{q}_pct"] = pct(v["elements"][: i + 1].sum(), n)
    return row


def check_old_histogram(size, actual):
    """Check every absolute distance, direction and sign flip against the first run."""
    with gzip.open(DATA / str(size) / "ulp_hist.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            series = actual[r["model"]]
            i = int(r["abs_ulp"])
            expected = [
                int(r[k]) for k in ("count", "negative", "positive", "sign_flip")
            ]
            check(expected[0] > 0 and series[:, i].tolist() == expected, r)
            series[:, i] = 0
    check(not any(a.any() for a in actual.values()), "missing historical bins")


def report(size, work, folder):
    with (DATA / str(size) / "ulp_models.csv").open() as f:
        models = [
            r for r in csv.DictReader(f) if r["status"] in ("original", "reserve_alt03")
        ]
    entries, exps, counts, actual = [], [], {}, {}
    common = None

    def add(name, h, num, repo=""):
        v = vectors(h)
        meta = {"size": size, "model": name, "models": num}
        stats = summary(v)
        entries.append({**meta, **stats, "repo": repo})
        print(
            size,
            name,
            "small%",
            round(stats["small_pct"], 3),
            "tail coverage%",
            round(stats["coverage_gt127_pct"], 3),
            "ULP sum%",
            round(stats["coverage_ulp_sum_pct"], 3),
        )
        by_exp = {k: x.reshape(256, 128).sum(axis=1) for k, x in v.items()}
        for e in np.flatnonzero(by_exp["elements"]):
            exps.append(
                {
                    **meta,
                    "base_exponent": int(e),
                    **{k: int(x[e]) for k, x in by_exp.items()},
                }
            )
        return v["elements"]

    for row in models:
        name = row["model"]
        path = work / str(size) / (name + ".csv")
        rows = reference(size, name)
        signed = sum(load_counts(path, rows).values())
        h, matrices = load_magnitude(path, rows)
        check(signed[2].sum() == 0 and h[FINITE:].sum() == 0, name)
        check(int(row["finite"]) == h[..., 0].sum(), name)
        check(
            np.array_equal(
                matrices[..., 0].sum(axis=(1, 2, 3)), [int(r["elements"]) for r in rows]
            ),
            name,
        )
        actual[name] = np.array(distribution(signed))
        base = add(name, h, 1, row["repo"])
        if common is not None:
            check(np.array_equal(common, base), ("reference mismatch", name))
        common = base
        counts[name] = h

    check_old_histogram(size, actual)
    original = [r["model"] for r in models if r["status"] == "original"]
    check(len(original) == (10 if size == 14 else 9), original)
    total = sum(counts[k] for k in original)
    add("original_valid", total, len(original))
    if size == 32:
        add("original_without_s09", total - counts["s09"], 8)
        add("valid_plus_s11", total + counts["s11"], 10)
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "ulp_magnitude.csv", entries)
    write(folder / "ulp_exponents.csv", exps)
    np.savez_compressed(folder / "ulp_magnitude.npz", **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--size", choices=(14, 32), type=int, nargs="+", default=[14, 32]
    )
    parser.add_argument("--out", default=DATA, type=Path)
    args = parser.parse_args()
    for size in args.size:
        report(size, args.work, args.out / str(size))
