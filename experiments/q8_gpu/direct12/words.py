"""Two adjacent MMA operands per vectorized lane. Always one root stream per matrix."""

import numpy as np
from base import tiles
from directory import LARGE, SHAPES, directory_bytes, encode_counts
from fragments import EXTENDED, SHIFTED, SMALL, capacity


GATE = (24576, 4096)


def cycle_literals(counts, shape, cap):
    """Map the regular Gate/Up pool into CTA order once during packing.

    A warp still owns one 16-row stripe. All stripes with the same stripe
    index modulo the CTA count share one literal pool. Each pointer is
    relative to that pool. A skewed distribution may need the standard
    extended ring instead.
    """
    _, blocks, _ = SHAPES[shape]
    first = counts.size * 48
    stripes = counts.reshape(-1, shape[1] // 32).sum(axis=1)
    block = np.arange(stripes.size) % blocks
    ids = np.repeat(block, stripes)
    total = np.bincount(ids, minlength=blocks)
    if total.max() > cap:
        return None
    order = np.argsort(ids, kind="stable")
    offsets = np.full(directory_bytes(shape) // 4, first + len(ids), dtype="<u4")
    offsets[:blocks] = first + np.cumsum(total) - total
    addr = np.empty(len(ids), dtype="<u4")
    addr[order] = (np.arange(len(ids)) + first - offsets[ids[order]]) * 16
    return offsets, addr, order


def pack_root(packer, root, mixed=False, *, cyclic=False):
    if mixed and cyclic:
        raise ValueError("The cyclic layout requires a full Direct12 root")
    shape = root.shape
    if (
        shape not in SHAPES
        or root.dtype != np.dtype("<u2")
        or not root.flags.c_contiguous
    ):
        raise ValueError("Expected contiguous Qwen3-8B BF16")
    n = root.size
    for shifted in (False, True):
        if shifted and shape != (24576, 4096):
            break
        shift = np.uint16(512 if shifted else 256)
        data = packer.pack("r12", root + shift, None)
        raw = data[3 * n // 2 :].reshape(-1, 16)
        raw.view("<u2")[:] -= shift
        low = data[:n].view("<u4").reshape(-1, 2, 32, 2)
        high = data[n : 3 * n // 2].view("<u4").reshape(-1, 2, 32)
        if mixed:
            low = low[:, 1:]
            high = high[:, 1:]
        bad = low[:, :, :, 0] == 0
        ids = low[:, :, :, 1][bad]
        if mixed:
            raw = raw[ids - n * 3 // 32]
        elif raw.shape[0] != ids.size or not np.array_equal(
            ids, n * 3 // 32 + np.arange(ids.size)
        ):
            raise ValueError("unexpected literal order")
        packet = 56 if mixed else 48
        at = packet * (n // 512)
        counts = bad.sum(axis=(1, 2))
        for mode in (
            (SHIFTED,) if shifted else (SMALL, EXTENDED) if shape in LARGE else (SMALL,)
        ):
            offsets = encode_counts(counts, shape, mode == EXTENDED, shifted)
            if offsets is None:
                continue
            offsets += at - n * 3 // 32
            cap = capacity(shape, mode)
            if cyclic and shape == GATE and mode == SMALL:
                plan = cycle_literals(counts, shape, cap)
                if plan is None:
                    continue
                offsets, addr, order = plan
                raw = raw[order]
                low[:, :, :, 1][bad] = addr
            else:
                low[:, :, :, 1][bad] = (np.arange(ids.size) + at) % cap * 16
            parts = []
            if mixed:
                parts.append(tiles(root)[:, :, 0].copy().view("u1").reshape(-1, 512))
            parts.extend(
                [
                    low.transpose(0, 2, 1, 3).copy().view("u1").reshape(n // 512, -1),
                    high.transpose(0, 2, 1).copy().view("u1").reshape(n // 512, -1),
                ]
            )
            body = np.concatenate(parts, axis=1)
            return np.concatenate(
                [offsets.view("u1"), body.ravel(), raw.ravel()]
            ), mode + 4 * int(mixed)
    raise OverflowError("Literal capacity exhausted")


def verify_root(root, stream, code, *, cyclic=False):
    if cyclic and code >= 4:
        raise ValueError("The cyclic layout requires a full Direct12 root")
    if code not in (0, 1, 2, 4, 5, 6):
        raise ValueError("mode")
    mode = code % 4
    mix = code // 4
    shifted = mode == SHIFTED
    shape = root.shape
    cap = capacity(shape, mode)
    skip = directory_bytes(shape, shifted)
    if (
        stream.ndim != 1
        or stream.size < skip + shape[0] * shape[1] * (768 + 128 * mix) // 512
        or stream.dtype != np.uint8
        or stream.size % 16
        or not stream.flags.c_contiguous
    ):
        raise ValueError("shape")
    nb = root.size // 512
    stride = 768 + mix * 128
    off = stream[:skip].view("<u4")
    batch = stream[skip : skip + nb * stride].reshape(-1, stride)
    pool = stream[skip + nb * stride :].view("<u2").reshape(-1, 8)
    low = (
        batch[:, mix * 512 : 512 + 256 * mix]
        .view("<u4")
        .reshape(nb, 32, 2 - mix, 2)
        .transpose(0, 2, 1, 3)
    )
    high = (
        batch[:, 512 + 256 * mix :]
        .view("<u4")
        .reshape(nb, 32, 2 - mix)
        .transpose(0, 2, 1)
    )
    raw = low[:, :, :, 0] == 0
    if cyclic and shape == GATE and mode == SMALL:
        # Independent inverse using the actual block and local address.
        # Validate both the bounds and the canonical order, even if two
        # original BF16 fragments happen to have identical values.
        blocks = SHAPES[shape][1]
        starts = np.nonzero(raw)[0] // (shape[1] // 32) % blocks
        first = nb * (stride // 16)
        bounds = np.full(len(off), first + len(pool), dtype=np.int64)
        cursor = first
        selected = np.empty(len(starts), dtype=np.int64)
        address = low[:, :, :, 1][raw]
        for cta in range(blocks):
            bounds[cta] = cursor
            mask = starts == cta
            local = address[mask]
            if len(local) > cap or not np.array_equal(
                local, np.arange(len(local)) * 16
            ):
                raise ValueError("cyclic address")
            selected[mask] = cursor - first + local // 16
            cursor += len(local)
        if cursor != first + len(pool) or not np.array_equal(bounds, off):
            raise ValueError("cyclic directory")
        pool = pool[selected]
    else:
        ref = encode_counts(raw.sum(axis=(1, 2)), shape, mode == EXTENDED, shifted)
        if (
            ref is None
            or not np.array_equal(ref + nb * 8 * mix, off)
            or off[-1] != nb * (stride // 16) + len(pool)
        ):
            raise ValueError("directory")
        if not np.array_equal(
            low[:, :, :, 1][raw],
            (np.arange(len(pool)) + nb * (stride // 16)) % cap * 16,
        ):
            raise ValueError("address")
    if mix and not np.array_equal(
        batch[:, :512].view("<u2").reshape(-1, 32, 8),
        tiles(root)[:, :, 0].reshape(-1, 32, 8),
    ):
        raise ValueError("raw tile")
    # Escaped high words are ignored by the device, but still carry the
    # original complementary nibbles. Check those bytes independently.
    masked = ((pool + np.uint16(512 if shifted else 256)) >> 8).astype("u1")
    nibbles = masked.view("<u4") & 0x87878787
    folded = nibbles[:, 0] | (nibbles[:, 1] << 4) | (nibbles[:, 1] >> 28)
    if not np.array_equal(high[raw], folded):
        raise ValueError("corrupt literal nibbles")
    bias = (54 if shifted else 55) * 0x01010101
    j = 0
    for y in range(0, shape[0], 128):
        start = y * shape[1] // 512
        sl = slice(start, start + 128 * shape[1] // 512)
        h = high[sl]
        a = (h & 0x87878787) + bias
        b = (((h >> 4) | (h << 28)) & 0x87878787) + bias
        out = np.stack([a, b], axis=-1).view("u1").astype("<u2") << 8
        out |= low[sl].view("u1")
        k = j + int(raw[sl].sum())
        out[raw[sl]] = pool[j:k]
        if not np.array_equal(
            out, tiles(root[y : y + 128])[:, :, mix:].reshape(out.shape)
        ):
            raise ValueError(("mismatch", code, y))
        j = k
    if j != len(pool):
        raise ValueError("unused")


def _permute(stream, n, undo):
    if (
        stream.ndim != 1
        or not stream.flags.c_contiguous
        or stream.dtype != np.uint8
        or n <= 0
        or n % 512
        or stream.size < 128 + n
    ):
        raise ValueError("Expected one contiguous U8S stream with complete 16x32 tiles")
    a, b = (32, 2) if undo else (2, 32)
    dst = stream.copy()
    dst[128 : 128 + n] = (
        stream[128 : 128 + n].reshape(-1, a, b, 8).swapaxes(1, 2).ravel()
    )
    return dst


def zip_tags(stream, n):
    """Interleave the two half-tiles. Keep the header and literal pool intact."""
    return _permute(stream, n, False)


def unzip_tags(stream, n):
    """Return the canonical U8S bytes for validation by the original decoder."""
    return _permute(stream, n, True)
