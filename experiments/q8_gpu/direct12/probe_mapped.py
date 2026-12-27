"""Exercise Direct12+C mixed and specialized decoders with saturated packets."""

import argparse
from pathlib import Path

import numpy as np
from codec.packing import Packer
from common.abi import _check
from flat import NoFit
from layout import specialization
from mapped import Mapped, mapped_code
from probe_multi import Codec, Runtime
from probe_words import boundary
from report_checks import CASES
from words import pack_root, verify_root


def stress(root, code, shift=0):
    """Fill the short and full correction slots of the first and last packets."""
    n, d = root.shape
    b = root.copy()
    # Each 16-row stripe has 16 different common pairs. The long format
    # exhausts the 384-entry prefix even before considering private pairs.
    common = 144 if code == 208 else 384
    rows = (np.arange(n) % common)[:, None]
    b[:, ::2] += (rows % 32 - 16).astype("<u2")
    b[:, 1::2] += (rows // 32 - 6 + shift).astype("<u2")
    cap = 96 if code == 211 else 64
    raw = 32 if code else 33
    for i, j in ((0, 0), (n - 16, d - 32)):
        r, c = np.divmod(np.arange(cap + raw), 16)
        x, y = i + r, j + 2 * c
        b[x[:cap], y[:cap]] = root[x[:cap], y[:cap]] - np.uint16(127)
        b[x[:cap], y[:cap] + 1] = root[x[:cap], y[:cap] + 1] + np.uint16(53)
        b[x[cap:], y[cap:]] ^= np.uint16(0x8000)
    if not code:
        b[-16:, -32::2] = root[-16:, -32::2] ^ np.uint16(0x8000)
    return b


def packet(root, code, mapped, native, shift=0):
    b = stress(root, code, shift)
    codec = mapped
    try:
        data, stats = mapped.pack(root, b)
    except NoFit:
        if code:
            raise
        codec = native
        data, stats = native.pack(root, b, 9)
        tag = specialization(stats)
        if tag != 9 or not stats[3] or not stats[5]:
            raise ValueError(("missing dense correction", tag, stats))
    else:
        tag = mapped_code(stats)
        if tag != code or stats[3] != 32 or stats[4] != stats[5]:
            raise ValueError(("wrong saturation", code, tag, stats))
    if not np.array_equal(codec.unpack(root, data), b):
        raise ValueError(("round trip", tag))
    return b, data, tag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path)
    p.add_argument("--mapped-c", type=Path, required=True)
    p.add_argument("--codec", type=Path, default=Path("experiments/q8_gpu/c/codec.so"))
    p.add_argument("--pack", type=Path, default=Path("build/pack.so"))
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    if not args.cpu_only and not args.lib:
        p.error("GPU probes need --lib")
    eng = None if args.cpu_only else Runtime(args.lib)
    packer, mapped, native = Packer(args.pack), Mapped(args.mapped_c), Codec(args.codec)
    for shape, modes in CASES.items():
        for mode in modes:
            try:
                a = boundary(shape, mode, False)
                root, observed = pack_root(packer, a, cyclic=True)
                if mode != observed:
                    raise ValueError(("root mode", shape, mode, observed))
                verify_root(a, root, mode, cyclic=True)
                packed = [
                    packet(a, code, mapped, native, i)
                    for i, code in enumerate([208, 209, 211, 209, 0, 0])
                ]
                for mixed in (0, 1, 2):
                    chosen = [*packed[: 4 - mixed], *packed[4 : 4 + mixed]]
                    weights = [a] + [b for b, _, _ in chosen]
                    streams = [root] + [v for _, v, _ in chosen]
                    codes = [0] + [c for _, _, c in chosen]
                    print(
                        "PACK",
                        *shape,
                        mode,
                        mixed,
                        *codes[1:],
                        *(v.size for v in streams),
                        flush=True,
                    )
                    if eng is None:
                        continue
                    ptrs = [eng.upload(v) for v in streams]
                    for case in (
                        "041",
                        "0431",
                        "04213",
                        "42",
                        "314",
                        "4312",
                        "043",
                        "43",
                    ):
                        for height in (1, 2, 4, 8):
                            eng.check(
                                weights, ptrs, codes, case, height, 0, root_tag=8 + mode
                            )
                    eng.clear()
                del a, root, chosen, weights, streams, packed
            finally:
                if eng is not None:
                    eng.clear()
    if eng is not None:
        _check(eng.cuda.cudaDeviceReset())
    print("OK")


if __name__ == "__main__":
    main()
