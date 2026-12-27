"""Projection boundary checks with one-hot activations, suitable for Compute Sanitizer.

Run with multi/ and direct12/ on PYTHONPATH. Uses synthetic BF16 values to
force the exact small and extended ring limits, including the final partial CTA.
"""

import argparse
from pathlib import Path

import numpy as np
from codec.packing import Packer
from common.abi import _check
from directory import LARGE, SHAPES
from fragments import EXTENDED, SHIFTED, SMALL, capacity
from probe_multi import U8S, Runtime, make_root, make_u8s
from words import pack_root, verify_root, zip_tags


def boundary(shape, mode, mixed):
    root = make_root(shape)
    # Each 16x16 fragment has one 8-value lane for every output row
    # in [0,8) and input pair in [0,8). The other four BF16s appear
    # in the high half of the K step. Flip one exponent per lane.
    cap = capacity(shape, mode)
    seq = np.arange(cap)
    packet = seq // 32
    ids = (packet // (shape[1] // 32)) * 16 + (seq % 32) // 4
    cols = (packet % (shape[1] // 32)) * 32 + int(mixed) * 16 + seq % 4 * 2
    if mode == SHIFTED:
        # Exceed the 110..125 limit, but fit in the 108..123 window.
        root[ids, cols] = 0x3601
    else:
        root[ids, cols] = 0x3101
    root[-1, -1] = 0xB20A
    return root


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--pack", type=Path, default=Path("build/pack.so"))
    p.add_argument("--u8s", type=Path, default=Path("g109/build/native.so"))
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--cyclic", action="store_true")
    args = p.parse_args()
    engine = Runtime(args.lib)
    packer, codec = Packer(args.pack), U8S(args.u8s)
    for shape in SHAPES:
        modes = [SMALL]
        if shape in LARGE:
            modes.append(EXTENDED)
        if shape == (24576, 4096):
            modes.append(SHIFTED)
        for mode in modes:
            try:
                a = boundary(shape, mode, args.mixed)
                root, code = pack_root(packer, a, args.mixed, cyclic=args.cyclic)
                if code != mode + 4 * args.mixed:
                    raise ValueError(("Unexpected mode", shape, mode, code))
                verify_root(a, root, code, cyclic=args.cyclic)
                target, u = make_u8s(codec, a, 1)
                ptrs = [engine.upload(root), engine.upload(zip_tags(u, a.size))]
                print("PACK", shape, code, len(root), len(u))
                for h in (1, 2, 4, 8):
                    engine.check([a, target], ptrs, [0, 17], "01", h, 8 + code)
            finally:
                engine.clear()
    _check(engine.cuda.cudaDeviceReset())
    print("OK")


if __name__ == "__main__":
    main()
