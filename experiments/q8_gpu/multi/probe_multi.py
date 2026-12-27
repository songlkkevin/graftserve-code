"""Deterministic, untimed boundary probes for Compute Sanitizer, no PyTorch."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
from bank_multi import U8S, encode_base, specialization
from common.abi import INT, PTR, Item, Problem, _check
from grades import TierCodec

# Two rare formats at the beginning and end of each matrix. The other two
# slots hit the thresholds exactly. All dimensions are real kernel dimensions.
PROBES = {
    "o": (
        (4096, 4096),
        (64, 64),
        (136, 137),
        [("031", 1), ("243", 4), ("01234", 8), ("043", 8), ("34", 1)],
    ),
    "qkv": (
        (6144, 4096),
        (96, 96),
        (72, 169),
        [("0123", 8), ("41", 2), ("043", 8), ("34", 1)],
    ),
    "down": (
        (4096, 12288),
        (64, 128),
        (136, 73),
        [("042", 2), ("4123", 8), ("043", 8), ("34", 1)],
    ),
    "gate_up": (
        (24576, 4096),
        (96, 128),
        (72, 73),
        [("01342", 8), ("043", 8), ("34", 1)],
    ),
}


class Codec(TierCodec):
    name = "abc"
    fields = tuple(range(32))


def make_root(shape):
    """Finite BF16 pairs in all four exponent contexts, with alternating signs."""
    n, d = shape
    col = np.arange(d)
    which = (col >> (1 + col % 2)) & 1
    root = np.empty((n, d), dtype="<u2")
    root[:] = 0x3900 + (col & 127) + which * 512
    root[1::2] |= 0x8000
    return root


def make_stream(codec, root, slot, count, code):
    width = 8 if slot in (1, 3) else 9
    # Fill all common IDs repeatedly. An unseen pair inside [-128,127]^2
    # will therefore have to take a short slot.
    target = root.copy()
    ids = np.arange(len(root), dtype="<u2") % (1 << (width - 1))
    target[:, ::2] += (ids - np.uint16(128))[:, None]
    target[:, 1::2] += slot

    def replace(i, j, small, raw):
        rows, cols = np.divmod(np.arange(small + raw), 16)
        a, b = rows + i, 2 * cols + j
        target[a[:small], b[:small] + 1] += 60
        for offset in (0, 1):
            ix = (a[small:], b[small:] + offset)
            target[ix] = root[ix] + 0x700

    n, d = root.shape
    if slot <= 2:
        replace(0, 0, 0, 33)
        if slot == 2:
            replace(0, 32, 0, 128)
        replace(n - 16, d - 32, 0, 256)
    else:
        replace(0, 0, count, 32)
        replace(n - 16, d - 32, count, 32)
    encoded, stats = codec.pack(root, target, width)
    if (
        specialization(stats) != code
        or (slot == 1 and stats[3] != 2)
        or (slot == 2 and (stats[3] != 1 or stats[5] != 2))
        or (slot >= 3 and stats[7] != count)
        or not np.array_equal(codec.unpack(root, encoded), target)
    ):
        raise ValueError(("unexpected C encoding", slot, code, stats[:8]))
    return target, encoded


def make_u8s(codec, root, slot):
    # Exercise signed additions, the first/last literals, and the aligned lane tail.
    target = root.copy()
    target[:, 0::2] += np.uint16(3 * slot)
    target[:, 1::2] -= np.uint16(slot)
    n, d = root.shape
    for begin, end in ((0, 16), (n - 16, n)):
        col = 0 if not begin else d - 32
        target[begin:end, col : col + 32 : 4] ^= np.uint16(0x8000)
        target[begin:end, col + 2 : col + 32 : 4] += np.uint16(0x200)
    target[:, d // 2 - 1] ^= np.uint16(0x8000)
    data, code = codec.pack(root, target)
    if code != 16 or not np.array_equal(codec.unpack(root, data), target):
        raise ValueError(("U8S roundtrip", slot))
    return target, data


class Runtime:
    def __init__(self, lib):
        self.run = ct.CDLL(str(lib.resolve())).pd_run
        self.run.argtypes = [ct.POINTER(Problem), INT, INT, PTR, ct.POINTER(INT)]
        self.cuda = ct.CDLL("libcudart.so.12")
        _check(self.cuda.cudaSetDevice(0))
        self.owned = []

    def upload(self, a):
        ptr = PTR()
        _check(self.cuda.cudaMalloc(ct.byref(ptr), ct.c_size_t(a.nbytes)))
        self.owned.append(ptr)
        _check(self.cuda.cudaMemcpy(ptr, PTR(a.ctypes.data), ct.c_size_t(a.nbytes), 1))
        return ptr

    def check(self, weights, ptrs, codes, case, height, tag, *, root_tag=0):
        ids = list(map(int, case))
        n, d = weights[0].shape
        k = len(ids)
        p = Problem(root=ptrs[0], n=n, d=d, k=k, order=int(0 in ids), tile_n=root_tag)
        outputs = []
        for i, slot in enumerate(ids):
            rows = height if i == k - 1 else max(1, min(height, i + 1))
            # Cover both boundary packets, the extended 9-bit packet and
            # columns on either side of the phase/partition boundary.
            columns = [0, d - 1, 32, d // 2 - 1, d // 2, d // 4, 31, 63]
            cols = np.array(columns[:rows])
            if rows == 1 and i % 2:
                cols[0] = d - 1
            x = np.zeros((rows, d), dtype="<u2")
            x[np.arange(rows), cols] = 0x3F80
            y = self.upload(np.full((rows, n), 0xFFFF, dtype="<u2"))
            p.rows += rows
            p.models[i] = Item(
                ptrs[slot] if slot else None, self.upload(x), y, rows, codes[slot]
            )
            outputs.append((y, weights[slot][:, cols].T.copy()))
        meta = (INT * 3)()
        _check(self.run(ct.byref(p), tag, height, None, meta))
        if meta[1] == 2:
            p.partial = self.upload(
                np.full(meta[0] * k * height * n, np.nan, dtype="<f4")
            )
        elif meta[1] == 1:
            p.packed_x = self.upload(np.zeros(k * height * d, dtype="<u2"))
        elif meta[1] != 0:
            raise ValueError(list(meta))
        _check(self.run(ct.byref(p), tag, height, None, None))
        _check(self.cuda.cudaDeviceSynchronize())
        for (ptr, ref), slot in zip(outputs, ids):
            out = np.empty_like(ref)
            _check(
                self.cuda.cudaMemcpy(
                    PTR(out.ctypes.data), ptr, ct.c_size_t(out.nbytes), 2
                )
            )
            if not np.array_equal(out, ref):
                raise ValueError(
                    ("one-hot projection", case, height, slot, int((out != ref).sum()))
                )
        print("CHECK", case, height, tag, list(meta), flush=True)

    def clear(self):
        while self.owned:
            _check(self.cuda.cudaFree(self.owned.pop()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path)
    p.add_argument("--codec", type=Path, default=Path("experiments/q8_gpu/c/codec.so"))
    p.add_argument("--u8s", type=Path, help="U8S packer library in place of C")
    p.add_argument("--groups", nargs="+", choices=PROBES, default=list(PROBES))
    p.add_argument("--tags", nargs="+", type=int, default=[0])
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    if not args.cpu_only and args.lib is None:
        p.error("--lib is required for GPU probes")
    dev = None if args.cpu_only else Runtime(args.lib)
    codec = U8S(args.u8s) if args.u8s else Codec(args.codec)
    for g in args.groups:
        shape, counts, bounded, cases = PROBES[g]
        codes = (0, 16, 16, 16, 16) if args.u8s else (0, 8, 9, *bounded)
        if args.u8s:
            cases = [
                *cases,
                ("230", 8),
                ("3120", 8),
                ("41302", 8),
                ("4132", 8),
                ("01", 1),
            ]
        root = make_root((512, 128) if not dev else shape)
        weights = [root]
        ptrs = [dev.upload(encode_base(None, None, root, "bf16"))] if dev else []
        try:
            for i in range(1, 5):
                target, encoded = (
                    make_u8s(codec, root, i)
                    if args.u8s
                    else make_stream(
                        codec, root, i, counts[i - 3] if i >= 3 else 0, codes[i]
                    )
                )
                weights.append(target)
                if dev:
                    ptrs.append(dev.upload(encoded))
            print("PACK", g, root.shape, codes, flush=True)
            if dev:
                for case, height in cases:
                    for tag in args.tags:
                        dev.check(weights, ptrs, codes, case, height, tag)
        finally:
            if dev:
                dev.clear()
    if dev:
        _check(dev.cuda.cudaDeviceReset())
    print("OK")


if __name__ == "__main__":
    main()
