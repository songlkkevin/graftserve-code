"""Check the 128/64 and 160/96 single-table C profiles at the allocation boundaries."""

import argparse
from pathlib import Path

import numpy as np
from codec.packing import Packer
from common.abi import _check
from probe_mapped import packet as original_packet
from mapped import Mapped, mapped_code
from probe_multi import Codec, Runtime
from probe_words import boundary
from report_checks import CASES
from words import pack_root, verify_root


def stress(root, code, shift=0):
    """Fill the short and full correction slots of the first and last packets."""
    n, d = root.shape
    b = root.copy()
    cap, raw = (128, 64) if code == 213 else (160, 96)
    common = 512 - cap - raw
    rows = (np.arange(n) % common)[:, None]
    b[:, ::2] += (rows % 32 - 16).astype("<u2")
    b[:, 1::2] += (rows // 32 - 6 + shift).astype("<u2")
    for i, j in ((0, 0), (n - 16, d - 32)):
        r, c = np.divmod(np.arange(cap + raw), 16)
        x, y = i + r, j + 2 * c
        b[x[:cap], y[:cap]] = root[x[:cap], y[:cap]] - np.uint16(127)
        b[x[:cap], y[:cap] + 1] = root[x[:cap], y[:cap] + 1] + np.uint16(53)
        b[x[cap:], y[cap:]] ^= np.uint16(0x8000)
    return b


def packet(root, code, mapped, native, shift=0):
    if code not in (213, 215):
        return original_packet(root, code, mapped, native, shift)
    b = stress(root, code, shift)
    data, stats = mapped.pack(root, b)
    tag = mapped_code(stats)
    if tag != code or stats[3] != stats[6] or stats[4] != stats[5]:
        raise ValueError(("saturated repairs", code, stats))
    # Both boundaries reference all extra groups. The interior uses none.
    start = 128 + 4096 + root.size * 9 // 16
    h = data[start : start + root.size // 128].view("<u4") >> 30
    flag = 2 if code == 213 else 3
    if not (h[0] == h[-1] == flag and np.all(h[1:-1] == 0)):
        raise ValueError(("directory bits", code))
    if not np.array_equal(mapped.unpack(root, data), b):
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
                    for i, code in enumerate([208, 209, 211, 213, 215, 0])
                ]
                for mixed, selection in enumerate(
                    ((0, 1, 3, 4), (3, 2, 4, 0), (4, 5, 0, 3)), start=3
                ):
                    chosen = [packed[j] for j in selection]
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
