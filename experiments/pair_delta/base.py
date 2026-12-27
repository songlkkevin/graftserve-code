"""Lossless Direct12 and mixed 14-bit base layouts, independent of the variant."""

import numpy as np
from delta import check

BASES = ("direct12", "mixed14", "bf16")
SHIFT = np.uint16(256)


def tiles(root):
    """Order is [block, MMA, lane, BF16 in fragment]."""
    n, d = root.shape
    return root.reshape(n // 16, 2, 8, d // 32, 2, 2, 4, 2).transpose(0, 3, 4, 2, 6, 5, 1, 7)


def encode_base(packer, codec, root, mode):
    check(root)
    if mode not in BASES:
        raise ValueError(f"Unknown base mode {mode}")
    if mode == "bf16":
        return tiles(root).copy().view(np.uint8).ravel()
    # Shift just the offline encoding window from [112,127] to [110,125].
    # A wrapping addition on BF16 *bits* is reversible, including NaNs,
    # subnormals and both zeroes. Escapes must carry the original bits.
    count = root.size
    packets = count // 512
    packed = packer.pack("r12", root + SHIFT, None)
    packed[3 * count // 2 :].view(np.uint16)[:] -= SHIFT
    if mode == "direct12":
        return codec.reorder(packed, count)
    # Per 16x32 block, the first MMA has raw 16-bit values, the second
    # one has Direct12. Drop literals that belonged only to the first.
    first = tiles(root)[:, :, 0].copy().view(np.uint8).reshape(packets, 512)
    low = packed[:count].reshape(packets, 2, 256)[:, 1].copy()
    high = packed[count : 3 * count // 2].reshape(packets, 2, 128)[:, 1]
    literals = packed[3 * count // 2 :].reshape(-1, 16)
    words = low.view(np.uint32).reshape(packets, 32, 2)
    bad, lane = np.nonzero(words[:, :, 0] == 0)
    selected = literals[words[bad, lane, 1].astype(np.int64) - 48 * packets]
    words[bad, lane, 1] = (np.arange(len(selected)) + 56 * packets - lane).astype(np.uint32)
    return np.concatenate([np.concatenate([first, low, high], axis=1).ravel(), selected.ravel()])
