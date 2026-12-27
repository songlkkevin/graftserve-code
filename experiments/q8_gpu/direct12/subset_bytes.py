"""Whole-model serialized sizes and weight-only budgets. No GPU timings."""

import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

from budget import GROUPS
from report_paired import check, digest, table

COHORTS = {
    "ordinary": ("s02", "s04", "s06", "s07"),
    "pressure": ("s02", "s03", "s07", "s09"),
    "holdout": ("s04", "s05", "s08", "s10"),
}
KEYS = set(itertools.product(range(36), GROUPS))


def summarize(path, audit=None, *, bounds=None, mapped=None):
    roots = table(path / "cyclic.csv", True)
    delta = table(bounds or path / "paired.csv")
    size_key, hash_key = ("bytes", "sha256") if bounds else ("bytes16", "hash17")
    if bounds:
        check(
            all(r["codec"] == "c" and r["tag"] in ("8", "9") for r in delta.values()),
            "C audit required",
        )
    check(roots.keys() == KEYS and len(delta) == 1296, "incomplete byte audit")
    if mapped:
        from report_mapped import join, read_manifest

        check(bounds, "Mapped C requires --bounds")
        records = read_manifest(mapped)
        selected = join(records, delta)
        for key, (tag, size, _) in selected.items():
            if tag:
                delta[key] = {size_key: size, hash_key: records[key]["hash_c"]}
    if audit:
        seen = set()
        with audit.open() as f:
            for r in csv.DictReader(f):
                name, i, g = r["cohort"], int(r["layer"]), r["group"]
                b = roots[i, g]
                amounts = [int(delta[m, i, g][size_key]) for m in COHORTS[name]]
                check(
                    (name, i, g) not in seen
                    and r["mode"] == b["mode"]
                    and r["base_bytes"] == b["bytes"]
                    and int(r["delta_bytes"]) == sum(amounts)
                    and int(r["plans"]) == (110 if mapped else 130),
                    "real loader mismatch",
                    name,
                    i,
                    g,
                )
                seen.add((name, i, g))
        check(
            seen == set(itertools.product(COHORTS, range(36), GROUPS)),
            "loader coverage",
        )
    n = sum(int(r["elements"]) for r in roots.values())
    b = sum(int(r["bytes"]) for r in roots.values())
    for name, models in COHORTS.items():
        ds = []
        for m in models:
            items = [delta[m, i, g] for i, g in KEYS]
            check(
                all(digest(r[hash_key]) and int(r[size_key]) % 128 == 0 for r in items),
                "bad paired bytes",
            )
            ds.append(sum(int(r[size_key]) for r in items))
        for base in (True, False):
            for v in range(1 if base and not mapped else 2, 5):
                selected = [b + sum(t) for t in itertools.combinations(ds, v)]
                ref = n * (v + int(base)) * 2
                yield [
                    name,
                    int(base),
                    v,
                    len(selected),
                    b,
                    sum(ds),
                    b + sum(ds),
                    n * 10,
                    (b + sum(ds)) / (n * 10),
                    min(selected),
                    mean(selected),
                    max(selected),
                    ref,
                    ref / mean(selected),
                    0.95 * ref / mean(selected),
                ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--bounds", type=Path)
    p.add_argument("--mapped-c", type=Path)
    args = p.parse_args()
    rows = list(
        summarize(args.path, args.audit, bounds=args.bounds, mapped=args.mapped_c)
    )
    with args.out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "cohort",
                "active_base",
                "variants",
                "subsets",
                "base_bytes",
                "delta_bytes",
                "resident_bytes",
                "dense_resident_bytes",
                "resident_fraction",
                "active_min_bytes",
                "active_mean_bytes",
                "active_max_bytes",
                "dense_active_bytes",
                "ideal_weight_ratio",
                "ratio_at_95",
            ]
        )
        w.writerows(rows)
