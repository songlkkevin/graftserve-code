"""Pool integer spatial counts and calculate exact permutation controls."""

import argparse
import csv
from pathlib import Path

import numpy as np
from layout import GROUPS
from locality import CUTS, DEPTH, LAGS, PARTS, RESULTS, TILES, check, check_totals
from locality_mlp import MLP
from report import write


def pct(k, n):
    return round(100 * float(k) / float(n), 7) if n else ""


def neighbor(data, axis, j):
    """Both directions, weighting only endpoints that have a partner."""
    n, d = data["shape"].T
    length = d if axis == "h" else n
    s = data["small"]
    lag = LAGS[j]
    pairs = data[axis + "_pairs"][:, j].sum()
    anchors = data[axis + "_anchors"][:, j].sum()
    # Ratio of expected endpoint counts. Matrix shuffle fixes only the total.
    # The line shuffle fixes the count in each row (h) or column (v).
    valid = (length - lag) / length
    endpoints = valid * s
    matrix = endpoints * (s - 1) / (n * d - 1)
    line = valid * data[axis + "_within"] / (length - 1)
    return {
        "direction": axis,
        "lag": lag,
        "small_endpoints": int(anchors),
        "small_pairs": int(pairs),
        "observed_pct": pct(2 * pairs, anchors),
        "matrix_shuffle_pct": pct(matrix.sum(), endpoints.sum()),
        "line_shuffle_pct": pct(line.sum(), endpoints.sum()),
    }


def null_variances(n, d, s, row_pairs, col_pairs, a, b):
    """Variance in a fixed a x b block, preserving total or both channel axes."""
    total = n * d
    k = a * b
    mean = k * (s / total)
    uniform = mean * (1 - s / total) * (total - k) / (total - 1)
    # E[X(X-1)] by ordered pair category. Within one matrix permute entire
    # rows and entire columns independently, so all channel profiles survive.
    pr = (a / n) * ((a - 1) / (n - 1))
    pc = (b / d) * ((b - 1) / (d - 1))
    other = s * (s - 1) - row_pairs - col_pairs
    factorial = row_pairs * (a / n) * pc + col_pairs * (b / d) * pr + other * pr * pc
    return uniform, factorial + mean - mean**2


def tiles(data, a, b):
    n, d = data["shape"].T
    s = data["small"]
    name = f"{a}x{b}"
    hist = data[name]
    count = hist.sum(axis=1)
    values = np.arange(a * b + 1)
    check(np.array_equal(count * (a * b), n * d), name)
    check(np.array_equal(hist @ values, s), name)
    observed = hist @ (values**2) / count - (s / count) ** 2
    uniform, channels = null_variances(
        n, d, s, data["h_within"], data["v_within"], a, b
    )

    def rms(var):
        return round(float(np.sqrt(max(0, np.average(var, weights=count)))), 7)

    pooled = hist.sum(axis=0)
    cdf = pooled.cumsum()
    row = {
        "tile": name,
        "blocks": int(count.sum()),
        "empty": int(pooled[0]),
        "empty_pct": pct(pooled[0], count.sum()),
        "mean": round(s.sum() / count.sum(), 7),
    }
    for q in (50, 90, 99, 99.9):
        row["p" + str(q).replace(".", "_")] = int(
            cdf.searchsorted(count.sum() * q / 100)
        )
    row.update(
        maximum=int(np.flatnonzero(pooled)[-1]),
        within_matrix_rms=rms(observed),
        matrix_shuffle_rms=rms(uniform),
        channel_shuffle_rms=rms(channels),
    )
    return row


def describe(data):
    n = int(data["shape"].prod(axis=1).sum())
    s = int(data["small"].sum())
    row = {
        "elements": n,
        "small": s,
        "small_pct": pct(s, n),
        "isolated_pct": pct(data["isolated"].sum(), s),
    }
    for axis in ("h", "v"):
        stats = neighbor(data, axis, 0)
        row.update({axis + "_" + k: x for k, x in stats.items() if k.endswith("_pct")})
        row[axis + "_lag128_pct"] = neighbor(data, axis, LAGS.index(128))[
            "observed_pct"
        ]
        row[axis + "_top10_pct"] = pct(data[axis + "_top"].sum(), s)
    return row


def mlp_rows(size, folder, arrays):
    with np.load(folder / f"{size}_mlp.npz", allow_pickle=False) as data:
        c = data["channels"].astype(np.int64)
        hidden = int(data["hidden"])
    s = arrays["small"][:, CUTS.index(-10)].reshape(DEPTH[size], len(PARTS))
    check(np.array_equal(c.sum(axis=2), s[:, [PARTS.index(p) for p in MLP]]), size)
    check(c.max() <= hidden and c.min() >= 0, size)
    for layer, mat in enumerate(c):
        row = {"size": size, "layer": layer, "channels": mat.shape[1], "hidden": hidden}
        for name, x in zip(MLP, mat):
            high = x * 2 >= hidden
            row[name + "_dense_pct"] = pct(high.sum(), len(x))
            row[name + "_coverage_pct"] = pct(x[high].sum(), x.sum())
        corr = np.corrcoef(mat)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            row[MLP[i] + "_" + MLP[j] + "_r"] = round(float(corr[i, j]), 7)
        yield row


def compare_ulp(size, work, arr):
    """Cross-check the previous joint scan, including every layer and group."""
    depth = DEPTH[size]
    counts = arr["small"][:, CUTS.index(-10)].reshape(depth, len(PARTS))
    expected = np.stack(
        [
            counts[:, [PARTS.index(p) for p in parts]].sum(1)
            for parts in GROUPS.values()
        ],
        axis=1,
    )
    names = [f"s{i:02}" for i in range(1, 11) if (size, i) != (32, 8)]
    ids = [(str(i), g) for i in range(depth) for g in GROUPS]
    original = np.zeros((depth, 2), dtype=np.int64)
    for name in names:
        path = work / str(size) / f"{name}.csv"
        with path.open() as f:
            check([(r["layer"], r["group"]) for r in csv.DictReader(f)] == ids, path)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
            h = f["by_matrix"][..., 0]
        check(np.array_equal(h[:, :117].sum((1, 2, 3)), expected.ravel()), path)
        tail = h[:, :, :, 8:].sum((2, 3)).reshape(depth, len(GROUPS), 256).sum(1)
        model = np.stack((tail.sum(1), tail[:, :117].sum(1)), axis=1)
        original += model
        if name == "s09":
            s09 = model
    groups = [("original_valid", original, len(names))]
    if size == 32:
        groups.extend([("original_without_s09", original - s09, 8), ("s09", s09, 1)])
    for label, values, models in groups:
        for i, (large, hits) in enumerate(values):
            small = int(counts[i].sum()) * models
            yield {
                "size": size,
                "group": label,
                "models": models,
                "layer": i,
                "small": small,
                "gt127": large,
                "small_gt127": hits,
                "share_of_small_pct": pct(small, counts.sum() * models),
                "share_of_gt127_pct": pct(large, values[:, 0].sum()),
                "gt127_given_small_pct": pct(hits, small),
            }


def report(folder, sizes, output, ulp_work=None):
    summary, curves, blocks, layers, mlp, tail = [], [], [], [], [], []
    windows = {}
    for size in sizes:
        with np.load(folder / f"{size}.npz", allow_pickle=False) as raw:
            arr = dict(raw)
        check_totals(size, arr)
        order = [f"{i}.{p}" for i in range(DEPTH[size]) for p in PARTS]
        check(arr.pop("order").tolist() == order, size)
        check(tuple(arr.pop("cuts")) == CUTS and tuple(arr.pop("lags")) == LAGS, size)
        ids = np.repeat(np.arange(DEPTH[size]), len(PARTS))
        names = np.tile(PARTS, DEPTH[size])
        groups = {
            "all": ids >= 0,
            "layers_1_5": (ids >= 1) & (ids <= 5),
            "other_layers": (ids == 0) | (ids > 5),
        }
        groups.update({p: names == p for p in PARTS})
        mlp.extend(mlp_rows(size, folder, arr))
        with np.load(folder / f"{size}_mlp.npz", allow_pickle=False) as data:
            for i in (2, DEPTH[size] // 2):
                for p in MLP:
                    windows[f"{size}.{i}.{p}"] = data[f"{i}.{p}"]
        if size in (14, 32) and ulp_work:
            tail.extend(compare_ulp(size, ulp_work, arr))
        for j, cut in enumerate(CUTS):
            for group, chosen in groups.items():
                data = {k: v[chosen, j] for k, v in arr.items()}
                key = {"size": size, "cut_log2": cut, "group": group}
                summary.append({**key, **describe(data)})
                for axis in ("h", "v"):
                    for k in range(len(LAGS)):
                        curves.append({**key, **neighbor(data, axis, k)})
                for a, b in TILES:
                    blocks.append({**key, **tiles(data, a, b)})
            for i in range(DEPTH[size]):
                data = {k: v[ids == i, j] for k, v in arr.items()}
                per_part = {
                    p + "_pct": pct(x, n)
                    for p, x, n in zip(PARTS, data["small"], data["shape"].prod(axis=1))
                }
                layers.append(
                    dict(
                        size=size,
                        cut_log2=cut,
                        layer=i,
                        **describe(data),
                        share_of_small_pct=pct(
                            data["small"].sum(), arr["small"][:, j].sum()
                        ),
                        **per_part,
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("summary", summary),
        ("lags", curves),
        ("blocks", blocks),
        ("layers", layers),
        ("mlp", mlp),
        ("ulp_layers", tail),
    ):
        write(output / (name + ".csv"), rows)
    np.savez_compressed(output / "windows.npz", **windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--size", type=int, choices=DEPTH, nargs="+", default=list(DEPTH)
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "qscale/locality")
    parser.add_argument(
        "--ulp-work", type=Path, help="Optional existing --by-magnitude output"
    )
    args = parser.parse_args()
    report(args.folder, args.size, args.out, args.ulp_work)
