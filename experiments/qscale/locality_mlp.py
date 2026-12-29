"""Small-weight concentration along the shared MLP intermediate channel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from locality import CUTS, DEPTH, PARTS, check, load_base

MLP = ("gate", "up", "down")


def channels(a, layer):
    # Gate/Up rows and Down columns refer to the same intermediate feature.
    counts = []
    for name in MLP:
        x = a[f"{layer}.{name}"]
        m = (x & 0x7FFF) < (117 << 7)
        counts.append(m.sum(axis=0 if name == "down" else 1, dtype=np.int32))
    return np.stack(counts)


def run(size, folder):
    from stream import log

    with np.load(folder / f"{size}.npz", allow_pickle=False) as raw:
        totals = raw["small"][:, CUTS.index(-10)].reshape(DEPTH[size], len(PARTS))
        expected = totals[:, [PARTS.index(p) for p in MLP]]
    a = load_base(size)
    with ThreadPoolExecutor(4) as pool:
        data = np.stack(list(pool.map(lambda i: channels(a, i), range(DEPTH[size]))))
    check(np.array_equal(data.sum(axis=-1), expected), size)
    hidden = a["0.gate"].shape[1]
    check(hidden < 65536 and data.max() <= hidden, size)
    # A fixed window for illustration only. All statistics use full projections.
    examples = {}
    for layer in (2, DEPTH[size] // 2):
        for p in MLP:
            m = (a[f"{layer}.{p}"][:128, :256] & 0x7FFF) < (117 << 7)
            examples[f"{layer}.{p}"] = np.packbits(m, axis=1)
    np.savez_compressed(
        folder / f"{size}_mlp.npz",
        channels=data.astype("<u2"),
        hidden=hidden,
        **examples,
    )
    log("MLP complete", size, data.shape, hidden)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=DEPTH)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.size, args.folder)
