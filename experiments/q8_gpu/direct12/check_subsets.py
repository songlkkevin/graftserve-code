"""Exercise a compiled library without dispatching any CUDA work.

The real Python command builds each descriptor from the same five addresses.
Only the plan form of pd_run is called. CPU-only tensor stand-ins permit CUDA
to be hidden throughout this test, including shared-object loading.
"""

import argparse
import ctypes as ct
import sys
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bank_multi import Bank, order
from common.abi import INT, PTR, Problem
from report_checks import CASES
from subset_plan import reference
from test_multi import Tensor


def query(lib, *, context_c=False, codes=()):
    lib = ct.CDLL(str(lib.resolve()))
    lib.pd_run.argtypes = [ct.POINTER(Problem), INT, INT, PTR, ct.POINTER(INT)]
    checks = rejects = peak = 0
    for shape, modes in CASES.items():
        n, d = shape
        for mode in modes:
            b = Bank.__new__(Bank)
            b.shape, b.lib, b.device, b.root_tag = shape, lib, 0, 8 + mode
            b.codes = codes or (
                (0, 8, 137, 72, 9) if context_c else (0, 17, 17, 17, 17)
            )
            b.sizes = (
                n * d * 3 // 2 + 8192,
                *(n * d + 2048 * (j + 1) for j in range(4)),
            )
            b.buffers = tuple(Tensor((t,), 1) for t in b.sizes)
            b.pointers = tuple(t.data_ptr() for t in b.buffers)
            for k in range(2, 6):
                for ids in permutations(range(5), k):
                    active = int(0 in ids)
                    for h in (1, 2, 4, 8):
                        rows = [1 + (i % h) for i in range(k - 1)] + [h]
                        x = [Tensor((t, d)) for t in rows]
                        c = b.prepare_decode(x, ids=ids)
                        ref = reference(
                            shape,
                            mode,
                            active,
                            k - active,
                            h,
                            context_c=context_c,
                            codes=tuple(b.codes[s] for s in ids if s) if codes else (),
                        )
                        observed = [c.parts, c.kind, c.shared]
                        if (
                            observed != ref
                            or c.p.root != b.pointers[0]
                            or c.p.tile_n != 8 + mode
                            or c.p.order != active
                            or c.p.k != k
                            or c.p.rows != sum(rows)
                        ):
                            raise ValueError(
                                ("plan", shape, mode, ids, h, observed, ref)
                            )
                        peak = max(peak, c.shared)
                        for i, j in enumerate(order(ids)):
                            e = c.p.models[i]
                            s = ids[j]
                            if (
                                e.x != x[j].addr
                                or e.y != c.out[j].addr
                                or e.rows != rows[j]
                                or e.offset != b.codes[s]
                                or e.delta != (b.pointers[s] if s else None)
                            ):
                                raise ValueError(("address", shape, mode, ids, h, i))
                        if any(c.p.models[j].delta for j in range(k, 8)):
                            raise ValueError("Inactive stream in descriptor")
                        charged = sum(b.sizes[j] for j in set(ids) | {0}) + 2 * sum(
                            rows
                        ) * (n + d)
                        if b.budget(ids, rows)["q"] != charged:
                            raise ValueError("Unexpected active bytes")
                        checks += 1
            # Negative calls must always use a plan, including height zero.
            p = c.p
            for item, attr, bad in [
                (p, "k", 1),
                (p, "k", 6),
                (p, "tile_n", 7),
                (p, "tile_n", 11),
                (p, "order", 0),
                (p, "d", d + 32),
                (p, "root", None),
                (p.models[0], "offset", 17),
                (p.models[1], "offset", 16),
                (p.models[1], "delta", None),
                (p.models[1], "rows", 9),
            ]:
                v = getattr(item, attr)
                setattr(item, attr, bad)
                rc = lib.pd_run(ct.byref(p), 0, 8, None, (INT * 3)())
                setattr(item, attr, v)
                if rc >= 0:
                    raise ValueError(("descriptor accepted", shape, mode, attr, bad))
                rejects += 1
            for tag, h in ((0, 0), (1, 8), (0, 3), (0, 16)):
                if lib.pd_run(ct.byref(p), tag, h, None, (INT * 3)()) >= 0:
                    raise ValueError(("invalid schedule accepted", tag, h))
                rejects += 1
    print(checks, "valid plans,", rejects, "rejected plans, peak shared bytes", peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("--direct12-c", action="store_true")
    parser.add_argument("--mapped-c", action="store_true")
    args = parser.parse_args()
    with patch.dict(
        sys.modules, torch=SimpleNamespace(bfloat16=2, float32=4, empty=Tensor)
    ):
        if args.mapped_c:
            for codes in [
                (0, 208, 208, 208, 208),
                (0, 209, 209, 209, 209),
                (0, 209, 208, 208, 209),
                (0, 208, 211, 209, 211),
                (0, 211, 137, 208, 9),
                (0, 8, 137, 72, 9),
                (0, 9, 73, 208, 211),
                (0, 9, 137, 73, 169),
                (0, 208, 209, 169, 208),
                (0, 208, 213, 208, 213),
                (0, 215, 211, 209, 213),
                (0, 208, 215, 215, 215),
                (0, 215, 9, 209, 213),
                (0, 215, 215, 215, 215),
            ]:
                query(args.lib, context_c=True, codes=codes)
        else:
            query(args.lib, context_c=args.direct12_c)
