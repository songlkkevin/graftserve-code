"""Validate the fixed 64-short, 32-raw paired layout on CPU and H20."""

import argparse
from pathlib import Path

import numpy as np
from codec.packing import Packer
from common.abi import _check
from directory import LARGE, SHAPES
from flat import Flat, NoFit
from fragments import EXTENDED, SHIFTED, SMALL
from probe_multi import Runtime, make_root
from probe_words import boundary
from words import pack_root, verify_root


def target(a, width, extra=False):
    # Place one palette ID on each row. Groups of 16 adjacent IDs occur
    # together so the 416-entry case deterministically overflows 160 entries.
    n, d = a.shape
    b = a.copy()
    ids = np.arange(n) % ((1 << width) - 96)
    b[:, 0::2] += ((ids % 32) - 16).astype("<u2")[:, None]
    b[:, 1::2] += (ids // 32).astype("<u2")[:, None]
    # Force all patch slots on the first and last packet, with an odd
    # number of shorts on a middle packet. Both sides use stored BF16 bits.
    for i, j, short, raw in [
        (0, 0, 64, 32 + int(extra)),
        (0, 32, 63, 1),
        (n - 16, d - 32, 64, 32),
    ]:
        rows, cols = np.divmod(np.arange(short + raw), 16)
        x, y = rows + i, 2 * cols + j
        b[x[:short], y[:short] + 1] += 64
        for off in (0, 1):
            at = x[short:], y[short:] + off
            b[at] = a[at] + 0x700
    return b


def stream(codec, a, width):
    b = target(a, width)
    data, stats = codec.pack(a, b, 0)
    if tuple(stats[:7]) != (width, 191, 65, 32, 64, 64, 32) or not np.array_equal(
        codec.unpack(a, data), b
    ):
        raise ValueError(("Unexpected paired stream", width, stats))
    return b, data


def cpu(codec):
    a = make_root((16 * 104, 256))
    for width in (8, 9):
        stream(codec, a, width)
        try:
            codec.pack(a, target(a, width, True), 0)
        except NoFit:
            continue
        raise AssertionError("33 full pairs must trigger fallback")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode_group = p.add_mutually_exclusive_group()
    mode_group.add_argument("--lib", type=Path)
    mode_group.add_argument("--cpu-shapes", action="store_true")
    p.add_argument("--flat", type=Path, required=True)
    p.add_argument("--pack", type=Path, default=Path("build/pack.so"))
    args = p.parse_args()
    codec = Flat(args.flat)
    cpu(codec)
    if args.lib is not None or args.cpu_shapes:
        engine = Runtime(args.lib) if args.lib else None
        packer = Packer(args.pack)
        for shape in SHAPES:
            modes = [SMALL]
            if shape in LARGE:
                modes.append(EXTENDED)
            if shape == (24576, 4096):
                modes.append(SHIFTED)
            for mode in modes:
                a = boundary(shape, mode, False)
                root, code = pack_root(packer, a, cyclic=True)
                if code != mode:
                    raise ValueError(("Unexpected mode", shape, mode, code))
                verify_root(a, root, code, cyclic=True)
                for width in (8,) if mode == SHIFTED else (8, 9):
                    try:
                        b, data = stream(codec, a, width)
                        tag = 16 + (width - 8) * 4 + mode
                        print("PACK", shape, tag, len(root), len(data))
                        if engine is None:
                            del b, data
                            continue
                        ptrs = [engine.upload(root), engine.upload(data)]
                        for h in (1, 2, 4, 8):
                            engine.check([a, b], ptrs, [0, tag], "01", h, tag)
                        del b, data
                    finally:
                        if engine is not None:
                            engine.clear()
                del a, root
        if engine is not None:
            _check(engine.cuda.cudaDeviceReset())
    print("OK")


if __name__ == "__main__":
    main()
