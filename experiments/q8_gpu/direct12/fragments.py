"""Lossless Direct12 arranged as one complete 16x16 MMA operand per tile.

The directory is indexed by stable output stripes, never by the activation
height. Literal addresses already name byte offsets into a shared-memory ring.
Only the four Qwen3-8B linear projections are supported.
"""

import numpy as np
from directory import LARGE, SHAPES, directory_bytes, encode_counts, layout

SMALL, EXTENDED, SHIFTED, NATURAL = range(4)
# The native exponent range [112,127] allows a single LOP3 for each
# group of four upper bytes. Each shape gets a larger literal ring.
NATIVE_RINGS = {
    (6144, 4096): 512,
    (4096, 4096): 512,
    (24576, 4096): 2048,
    (4096, 12288): 64,
}


def capacity(shape, mode):
    if shape not in SHAPES:
        raise ValueError("Unknown Direct12 matrix shape")
    if mode == NATURAL:
        return NATIVE_RINGS[shape]
    if mode == SMALL:
        return SHAPES[shape][2]
    if mode == EXTENDED and shape in LARGE:
        return LARGE[shape]
    if mode == SHIFTED:
        return layout(shape, True)[2]
    raise ValueError("Unknown literal staging mode")


def boundaries(counts, shape, mode):
    if mode == NATURAL:
        return encode_counts(counts, shape, ring=capacity(shape, mode))
    return encode_counts(counts, shape, mode == EXTENDED, mode == SHIFTED)


def encode(packer, root, *, prefer_native=False):
    """Use the D15 layout by default. Mode 3 also needs a native-window kernel."""
    shape = root.shape
    if (
        shape not in SHAPES
        or root.dtype != np.dtype("<u2")
        or not root.flags.c_contiguous
    ):
        raise ValueError("Expected a Qwen3-8B projection in BF16 bits")
    n = root.size
    for first in (112, 110, 108) if prefer_native else (110, 108):
        shifted = first == 108
        if shifted and shape != (24576, 4096):
            break
        shift = np.uint16((112 - first) * 128)
        data = packer.pack("r12", root + shift, None)
        raw = data[3 * n // 2 :]
        raw.view("<u2")[:] -= shift
        low = data[:n].view("<u4").reshape(-1, 32, 2)
        high = data[n : 3 * n // 2].reshape(-1, 128)
        escape = low[:, :, 0] == 0
        counts = escape.reshape(-1, 64).sum(axis=1)
        pointers = low[:, :, 1]
        ids = pointers[escape]
        if raw.size != 16 * ids.size or not np.array_equal(
            ids, n * 3 // 32 + np.arange(ids.size)
        ):
            raise ValueError("Invalid raw Direct12 literal addresses")
        modes = (
            (SHIFTED,) if shifted else (SMALL, EXTENDED) if shape in LARGE else (SMALL,)
        )
        if first == 112:
            modes = (NATURAL,)
        for mode in modes:
            index = boundaries(counts, shape, mode)
            if index is None:
                continue
            limit = capacity(shape, mode)
            pointers[escape] = (ids & (limit - 1)) * 16
            tiles = np.concatenate([low.view("u1").reshape(-1, 256), high], axis=1)
            return np.concatenate([index.view("u1"), tiles.ravel(), raw]), mode
    raise OverflowError("No literal ring covers this projection")


def verify(root, stream, mode):
    """Decode a tile at a time, checking both prefix boundaries and each ring slot."""
    from base import tiles

    n = root.size
    shape = root.shape
    cap = capacity(shape, mode)
    shifted = mode == SHIFTED
    skip = directory_bytes(shape, shifted)
    if (
        stream.ndim != 1
        or not stream.flags.c_contiguous
        or stream.dtype != np.uint8
        or stream.size < skip + n * 3 // 2
        or stream.size % 16
    ):
        raise ValueError("Invalid Direct12 byte count")
    prefix = stream[:skip].view("<u4")
    body = stream[skip : skip + n * 3 // 2].reshape(-1, 384)
    pool = stream[skip + n * 3 // 2 :].view("<u2").reshape(-1, 8)
    escape = body[:, :256].view("<u4").reshape(-1, 64, 2)[:, :, 0] == 0
    expected = boundaries(escape.sum(axis=1), shape, mode)
    if (
        expected is None
        or not np.array_equal(prefix, expected)
        or prefix[-1] != n * 3 // 32 + len(pool)
    ):
        raise ValueError("Invalid literal directory")
    bias = 56 if mode == NATURAL else 54 if shifted else 55
    used = 0
    per_row = shape[1] // 16
    for y in range(0, shape[0], 128):
        slab = body[y * per_row // 16 : (y + 128) * per_row // 16]
        low = slab[:, :256].reshape(-1, 32, 8)
        high = slab[:, 256:].view("<u4")
        a = (high & 0x87878787) + bias * 0x01010101
        b = (((high >> 4) | (high << 28)) & 0x87878787) + bias * 0x01010101
        bits = np.stack([a, b], axis=-1).view("u1").astype("<u2") << 8
        bits |= low
        words = low.view("<u4")
        addresses = words[:, :, 1][words[:, :, 0] == 0]
        stop = used + addresses.size
        ids = n * 3 // 32 + np.arange(used, stop)
        if not np.array_equal(addresses, ids % cap * 16):
            raise ValueError("Wrong shared-memory address")
        bits[words[:, :, 0] == 0] = pool[used:stop]
        if not np.array_equal(bits, tiles(root[y : y + 128]).reshape(bits.shape)):
            raise ValueError(("Direct12 restore mismatch", y))
        used = stop
    if used != len(pool):
        raise ValueError("Unused literals")
