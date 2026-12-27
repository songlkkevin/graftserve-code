"""Predict the split, scratch kind and dynamic shared bytes independently of CUDA."""

from check_compact import expected
from directory import layout
from fragments import capacity

PROBES = {
    "04": (1, 8),
    "031": (1, 2, 4, 8),
    "0431": (1, 2, 4, 8),
    "04213": (1, 2, 4, 8),
    "42": (1, 8),
    "314": (1, 8),
    "4312": (1, 8),
}


def reference(shape, mode, base, v, h, *, context_c=False, codes=()):
    if v == 1 and not context_c:
        return expected(shape, mode + 8, h)
    n, d = shape
    k = base + v
    down = d == 12288
    split = 6 if down else 1 if n == 24576 and mode != 2 else 4
    step, _, _ = layout(shape, mode == 2)
    warps = (16 if mode == 1 else 20) if down else step // (d // 32) * split
    pool = 16 * capacity(shape, mode) * (warps if down else 1)
    if codes and (not context_c or len(codes) != v):
        raise ValueError("Expected one C code per active variant")
    native = sum(c < 208 for c in codes)
    paired = (
        codes
        and v >= 2
        and mode == 0
        and h
        and all(c in (208, 209, 211, 213, 215, 9, 73, 137, 169) for c in codes)
        and native <= 2
        and not (native and any(c in (213, 215) for c in codes))
    )
    if paired:
        pool += (
            2048
            + 4096 * native
            + 1024 * warps * (v + sum(c in (209, 211, 213, 215) for c in codes))
        )
        if not native and n == 24576 and h == 8 and v == 3:
            return [split, 0, pool + 2 * k * h * (2 * d // 8 + 16)]
    elif context_c:
        pool += 4096 * v + 1024 * (warps + 1)
    width = d // 6 if down else d
    phase = next(
        z for z in (1, 2, 4, 8) if pool + (2 * width // z + 16) * k * h <= 227 * 1024
    )
    act = k * h * (width * 2 // phase + 16)
    sums = 0 if down or split == 1 else k * h * 16 * 4 * warps
    return [split, 2 if down else 0, max(pool + act, sums)]
