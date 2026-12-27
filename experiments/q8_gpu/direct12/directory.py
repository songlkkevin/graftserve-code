"""An optional lookup index over the existing Direct12 literal pool.

The original stream follows a 128-byte-aligned prefix. Stable output stripes
make the prefix independent of the active variant and activation height.
"""

import numpy as np

# Consecutive packets in a range, number of ranges including CTA padding,
# max literal fragments in a range. A fragment contains eight original BF16s.
SHAPES = {
    (6144, 4096): (640, 77, 128),
    (4096, 4096): (512, 64, 128),
    (24576, 4096): (2560, 77, 512),
    (4096, 12288): (64, 1560, 32),
}

# Guarded builds keep the small rings for ordinary matrices. Changing the
# capacity never changes the bytes in the prefix or the original payload.
LARGE = {(6144, 4096): 256, (24576, 4096): 1024, (4096, 12288): 256}


def layout(shape, shifted):
    if not shifted:
        return SHAPES[tuple(shape)]
    if tuple(shape) != (24576, 4096):
        raise ValueError("Shifted windows are only supported on Gate+Up")
    # Five stripes per CTA, four warps along K. Includes the last partial CTA.
    return 640, 308, 4096


def directory_bytes(shape, shifted=False):
    _, count, _ = layout(shape, shifted)
    return ((count + 32) // 32) * 128


def encode_counts(counts, shape, guarded=False, shifted=False, *, ring=None):
    step, groups, limit = layout(shape, shifted)
    if guarded and not shifted:
        limit = LARGE.get(tuple(shape), limit)
    if ring is not None:
        if (
            guarded
            or shifted
            or type(ring) is not int
            or ring <= 0
            or ring & (ring - 1)
        ):
            raise ValueError("Expected a power-of-two ring on the original grid")
        limit = ring
    packets = shape[0] * shape[1] // 512
    if counts.shape != (packets,) or counts.dtype.kind not in "iu":
        raise ValueError("Invalid Direct12 packet counts")
    if counts.min() < 0 or counts.max() > 64:
        raise ValueError("Invalid Direct12 escape count")
    sizes = np.add.reduceat(counts, np.arange(0, packets, step), dtype=np.int64)
    if len(sizes) > groups:
        raise ValueError("Missing ranges")
    if max(sizes) > limit:
        # Never clamp the count. The original no-index implementation handles
        # arbitrary concentrations of exceptional exponents.
        return None
    offsets = np.zeros(directory_bytes(shape, shifted) // 4, dtype="<u4")
    offsets[0] = packets * 48
    offsets[1 : len(sizes) + 1] = sizes
    np.cumsum(offsets, dtype="<u4", out=offsets)
    return offsets


def make_directory(packed, shape, guarded=False, shifted=False):
    packets = shape[0] * shape[1] // 512
    if packed.ndim != 1 or packed.dtype != np.uint8 or packed.size % 16:
        raise ValueError("Invalid Direct12 byte stream")
    words = packed[: packets * 768].view("<u4").reshape(packets, 192)
    # Every pointer is relative to its lane. The encoder walks the first
    # 32 lanes, then the second set of 32, before advancing to the next packet.
    low = words[:, :128].reshape(packets, 32, 2, 2)
    escapes = low[:, :, :, 0] == 0
    packet, half, lane = np.nonzero(escapes.transpose(0, 2, 1))
    first = packets * 48
    if packed.size != (first + len(lane)) * 16:
        raise ValueError("Incorrect Direct12 pool length")
    if not np.array_equal(
        low[packet, lane, half, 1] + lane, first + np.arange(len(lane))
    ):
        raise ValueError("Noncanonical Direct12 literal offset")
    return encode_counts(escapes.sum(axis=(1, 2)), shape, guarded, shifted)


def shifted_bytes(packer, reorder, root):
    # The default [110,125] ring already overflowed. Shift [108,123] to
    # the packer's native [112,127] in uint16 space. Correct the escapes.
    shift = np.uint16(512)
    packed = packer.pack("r12", root + shift, None)
    packed[3 * root.size // 2 :].view("<u2")[:] -= shift
    packed = reorder.reorder(packed, root.size)
    offsets = make_directory(packed, root.shape, shifted=True)
    return packed, offsets
