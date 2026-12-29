"""Layer contributions and contiguous concentration of large BF16 distances."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from layout import GROUPS
from locality import DEPTH, RESULTS
from report import check, write

OUT = RESULTS / "qscale/locality"
FIELDS = ("elements", "gt31", "gt127", "gt1023", "small", "small_gt127", "sum_gt127")


def pct(x, y):
    return round(100 * int(x) / int(y), 8)


def concentration(counts):
    """First window wins ties. Use exact integers when testing coverage."""
    x = np.asarray(counts, dtype=np.int64)
    total = int(x.sum())
    check(x.ndim == 1 and len(x) >= 10 and x.min() >= 0 and total > 0, x)
    order = np.argsort(-x, kind="stable")
    ranked = x[order].cumsum()
    cdf = np.r_[0, x.cumsum()]
    row = {
        "total": total,
        "peak_layer": int(order[0]),
        "peak_pct": pct(ranked[0], total),
        "layers_1_5_pct": pct(x[1:6].sum(), total),
        "top5_pct": pct(ranked[4], total),
    }
    for length in (5, 10):
        mass = cdf[length:] - cdf[:-length]
        start = int(np.argmax(mass))
        row[f"best{length}_start"] = start
        row[f"best{length}_end"] = start + length - 1
        row[f"best{length}_pct"] = pct(mass[start], total)
    for q in (50, 90):
        goal = (total * q + 99) // 100
        row[f"ranked_layers_{q}"] = int(ranked.searchsorted(goal)) + 1
        row[f"contiguous_layers_{q}"] = min(
            int(cdf.searchsorted(t + goal)) - i
            for i, t in enumerate(cdf)
            if t + goal <= total
        )
    return row


def read_model(size, name, work, q8):
    order = [(i, g) for i in range(DEPTH[size]) for g in GROUPS]
    if size == 8:
        data = {(int(r["layer"]), r["group"]): r for r in q8 if r["model"] == name}
        check(set(data) == set(order), name)
        counts = np.array(
            [[int(data[k][f]) for f in FIELDS[:4]] for k in order], np.int64
        )
    else:
        path = work / str(size) / f"{name}.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        check([(int(r["layer"]), r["group"]) for r in rows] == order, path)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as raw:
            h = raw["by_matrix"]
        check(h.shape == (len(order), 256, 2, 17, 2), path)
        # Axes after reduction: matrix, distance bit length, count / sum.
        a = h.sum((1, 2))
        small = h[:, :117].sum((1, 2))
        counts = np.stack(
            [
                a[:, :, 0].sum(1),
                *[a[:, k:, 0].sum(1) for k in (6, 8, 11)],
                small[:, :, 0].sum(1),
                small[:, 8:, 0].sum(1),
                a[:, 8:, 1].sum(1),
            ],
            axis=1,
        )
        check(np.array_equal(counts[:, 0], [int(r["elements"]) for r in rows]), path)
    result = counts.reshape(DEPTH[size], len(GROUPS), -1).sum(1)
    check(np.all(result[:, 0] == result[0, 0]), (size, name))
    return result


def audit(size, counts):
    folder = RESULTS / "q8_survey" if size == 8 else OUT.parent / str(size)
    hist = {k: np.zeros(65536, np.int64) for k in counts}
    with gzip.open(folder / "ulp_hist.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            hist[r["model"]][int(r["abs_ulp"])] += int(r["count"])
    for name, x in counts.items():
        h = hist[name]
        check(
            np.array_equal(
                x[:, :4].sum(0), [h.sum(), h[32:].sum(), h[128:].sum(), h[1024:].sum()]
            ),
            (size, name),
        )
        if size != 8:
            check(x[:, -1].sum() == h[128:] @ np.arange(128, 65536), (size, name))


def report(work, out):
    with (RESULTS / "q8_survey/ulp_matrices.csv").open() as f:
        q8 = list(csv.DictReader(f))
    with (OUT / "ulp_layers.csv").open() as f:
        ref = list(csv.DictReader(f))
    profiles, stats = [], []
    for size, depth in DEPTH.items():
        ids = [f"s{i:02}" for i in range(1, 11) if (size, i) != (32, 8)]
        names = ids + (["s11"] if size == 32 else [])
        data = {k: read_model(size, k, work, q8) for k in names}
        audit(size, data)
        groups = {k: [k] for k in names}
        groups["original_valid"] = ids
        if size in (8, 32):
            omit = "s01" if size == 8 else "s09"
            groups["original_without_" + omit] = [k for k in ids if k != omit]
        if size == 32:
            groups["valid_plus_s11"] = names
        for name, members in groups.items():
            values = sum(data[k] for k in members)
            key = {"size": size, "group": name, "models": len(members), "depth": depth}
            rows = [r for r in ref if int(r["size"]) == size and r["group"] == name]
            if rows:
                check(
                    np.array_equal(
                        values[:, [4, 2, 5]],
                        [
                            [int(r[k]) for k in ("small", "gt127", "small_gt127")]
                            for r in rows
                        ],
                    ),
                    key,
                )
            by_field = dict(zip(FIELDS, values.T))
            for layer, x in enumerate(values):
                profiles.append(
                    {
                        **key,
                        "layer": layer,
                        **dict(zip(FIELDS, x)),
                        "share_gt127_pct": pct(x[2], by_field["gt127"].sum()),
                        "gt127_rate_pct": pct(x[2], x[0]),
                        "small_given_gt127_pct": pct(x[5], x[2])
                        if size != 8 and x[2]
                        else "",
                    }
                )
            for field, counts in by_field.items():
                if field != "elements":
                    stats.append({**key, "measure": field, **concentration(counts)})
    # The 8B per-projection CSV supplies only the counts used above.
    for row in profiles:
        for field in FIELDS:
            row.setdefault(field, "")
    out.mkdir(exist_ok=True, parents=True)
    write(out / "tail_layers.csv", profiles)
    write(out / "tail_concentration.csv", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "work", type=Path, help="Existing 14B/32B --by-magnitude output"
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.work, args.out)
