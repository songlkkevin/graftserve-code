"""Check all compiled plan descriptors on a CPU host. Never launch GPU work."""

import argparse
import ctypes as ct
from pathlib import Path

from directory import LARGE, SHAPES, layout
from fragments import SHIFTED, capacity


def expected(shape, tag, height):
    n, d = shape
    kind, mode = tag & ~3, tag & 3
    if kind not in (8, 16, 20) or mode == 3 or (mode == 1 and shape not in LARGE):
        return
    if mode == SHIFTED and (kind == 20 or n != 24576):
        return
    if height not in (1, 2, 4, 8):
        return
    step, _, _ = layout(shape, mode == SHIFTED)
    cap = capacity(shape, mode)
    h = 8 if n == 24576 or (n == 6144 and mode == 1) else height
    down = d == 12288
    split = (
        6
        if down
        else 1
        if n == 24576 and mode != SHIFTED
        else 8
        if n == 4096 and kind == 8
        else 4
    )
    stripes = 20 if down else step // (d // 32)
    warps = stripes if down else stripes * split
    table = (warps + 1) * (256 if kind == 16 else 512) if kind != 8 else 0
    pool = 4 * cap * (warps if down else 1)
    pitch = d // (2 * (split if down else 1)) + 4
    x = 0 if kind == 8 and split == 8 and h == 1 else 2 * h * pitch
    sums = 0 if down or split == 1 else warps * 2 * h * 16
    return [split, 2 if down else 0, 4 * (pool + table + max(x, sums))]


def check(lib):
    from common.abi import INT, PTR, Problem

    fn = ct.CDLL(str(lib.resolve())).pd_run
    fn.argtypes = [ct.POINTER(Problem), INT, INT, PTR, ct.POINTER(INT)]
    checks = bad = 0
    for n, d in SHAPES:
        p = Problem(root=1, n=n, d=d, k=2, rows=2, order=1)
        p.models[0].rows = p.models[1].rows = 1
        p.models[1].delta = 1
        for h in (0, 1, 2, 3, 4, 8, 9):
            for tag in range(-1, 24):
                plan = (INT * 3)()
                rc = fn(ct.byref(p), tag, h, None, plan)
                ref = expected((n, d), tag, h)
                if ref is None:
                    if rc >= 0:
                        raise ValueError(
                            ("Expected rejection", n, d, h, tag, list(plan))
                        )
                    bad += 1
                else:
                    if rc or list(plan) != ref or plan[2] > 227 * 1024:
                        raise ValueError((n, d, h, tag, rc, list(plan), ref))
                    checks += 1
    print(checks, "valid plans", bad, "rejected plans")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib", type=Path)
    check(p.parse_args().lib)
