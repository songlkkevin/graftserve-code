"""Count per-block payloads, keeping matrix-wide overhead separate and reconciling the bill."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from report import IDS, N, read, save, unique_index

TRANSFORMS = ("t2", "raw", "xor")
LIMITS = (384, 416, 448, 512, 1024)


def collect(root, path, names):
    import numpy as np

    rows = read(path / "ulp_matrices.csv")
    extra = unique_index(read(path / "prefix_matrices.csv"), ["model", "layer", "group"])
    hist = defaultdict(Counter)
    for m in names:
        with np.load(root / "prefix_extra" / f"{m}.npz") as f:
            other = f["tails"].astype(np.int64)
        for i, r in enumerate(t for t in rows if t["model"] == m):
            layer, g = r["layer"], r["group"]
            x = extra[m, layer, g]
            with np.load(root / "ulp" / m / f"{int(layer):02d}_{g}.npz") as f:
                t2 = f["tails"].astype(np.int64)
            for method, h in zip(TRANSFORMS, (t2, *other[i])):
                fields, pre = (r, "") if method == "t2" else (x, method + "_")
                bits = int(float(fields[pre + "tag_width"]))
                assert h.sum() * 512 == int(r["elements"])
                assert int(np.arange(1025) @ h) == int(fields[pre + "side_bytes"])
                for side in np.flatnonzero(h):
                    size = 64 * bits + 4 + int(side)
                    hist[m, method][size] += int(h[side])
    save(
        path / "block_hist.csv",
        [
            dict(model=m, transform=t, payload_bytes=k, blocks=v)
            for (m, t), h in hist.items()
            for k, v in sorted(h.items())
        ],
    )


def summarize(path, names):
    packed = unique_index(read(path / "ulp_models.csv"), ["model"])
    extra = unique_index(read(path / "prefix_models.csv"), ["model"])
    hist = defaultdict(Counter)
    for r in read(path / "block_hist.csv"):
        hist[r["model"], r["transform"]][int(r["payload_bytes"])] += int(r["blocks"])
    result = []
    scopes = [(m, [m]) for m in names]
    if len(names) > 1:
        scopes.append(("all", names))
        scopes.append(("without_s01", [m for m in names if m != "s01"]))
    for name, ids in scopes:
        for method in TRANSFORMS:
            h = sum((hist[m, method] for m in ids), Counter())
            n = sum(h.values())
            assert n * 512 == N * len(ids)
            payload = sum(k * v for k, v in h.items())
            total = sum(
                int(packed[m,]["packed_bytes"] if method == "t2" else extra[m,][method + "_bytes"])
                for m in ids
            )
            assert 0 < total - payload <= (128 + 64 * 64 + 128 + 128) * 144 * len(ids)

            def quantile(q):
                running = 0
                for k in sorted(h):
                    running += h[k]
                    if 1000 * running >= q * n:
                        return k

            result.append(
                dict(
                    model=name,
                    transform=method,
                    blocks=n,
                    mean_bytes=payload / n,
                    p50=quantile(500),
                    p90=quantile(900),
                    p99=quantile(990),
                    p999=quantile(999),
                    maximum=max(h),
                    matrix_overhead=total - payload,
                    **{
                        f"over_{v}_pct": 100
                        * sum(count for size, count in h.items() if size > v)
                        / n
                        for v in LIMITS
                    },
                )
            )
    save(path / "blocks.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=Path("out"))
    p.add_argument("--collect", type=Path)
    p.add_argument("names", nargs="*", default=IDS)
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.path, args.names)
    summarize(args.path, args.names)
