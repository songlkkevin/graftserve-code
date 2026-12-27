"""CPU packer for lossless, warp-local BF16 pair dictionaries."""

import ctypes as ct
import struct
from pathlib import Path

import numpy as np

NAMES = ("u8s", "pair8", "fixed8", "wide9")
HEADER = 128
MAGIC = 0x02445047


def info(data):
    if (
        not isinstance(data, np.ndarray)
        or data.dtype != np.uint8
        or data.ndim != 1
        or not data.flags.c_contiguous
        or data.size < HEADER
    ):
        raise ValueError("Expected a contiguous pair-delta stream")
    magic, n, d, fmt, aliases, size = struct.unpack_from("<6I", data)
    if (
        magic != MAGIC
        or fmt >= len(NAMES)
        or size <= HEADER
        or (size + 127) // 128 * 128 != data.size
    ):
        raise ValueError("Invalid stream header")
    return (n, d), NAMES[fmt], aliases, size


def check(a):
    if (
        not isinstance(a, np.ndarray)
        or a.dtype != np.dtype("<u2")
        or a.ndim != 2
        or not a.flags.c_contiguous
        or not a.size
        or a.size > 2**29
        or a.shape[0] % 16
        or a.shape[1] % 32
    ):
        raise ValueError("Expected row-major BF16 bits and full 16 by 32 packets")


class Codec:
    def __init__(self, library):
        self.lib = lib = ct.CDLL(str(Path(library).resolve()))
        ptr, int32, size = ct.c_void_p, ct.c_int, ct.c_size_t
        lib.pd_pack.argtypes = [
            int32,
            int32,
            ptr,
            ptr,
            int32,
            int32,
            ct.POINTER(ptr),
            ct.POINTER(size),
        ]
        lib.pd_free.argtypes = [ptr]
        lib.pd_free.restype = None
        lib.pd_unpack.argtypes = [int32, int32, ptr, ptr, size, ptr]
        lib.pd_reorder.argtypes = [ptr, ptr, int32, size]

    def reorder(self, r12, count):
        """Convert one existing Direct12 base, shared across target models."""
        if r12.ndim != 1 or r12.dtype != np.uint8 or not r12.flags.c_contiguous:
            raise ValueError("Expected a Direct12 byte stream")
        out = np.empty_like(r12)
        if self.lib.pd_reorder(out.ctypes.data, r12.ctypes.data, count, out.size):
            raise ValueError("Invalid Direct12 dimensions or length")
        return out

    def pack(self, root, target, fmt, aliases=0):
        """None means this matrix exceeds the chosen format's slot capacity."""
        check(root)
        check(target)
        if target.shape != root.shape:
            raise ValueError("Mismatched matrices")
        p, size = ct.c_void_p(), ct.c_size_t()
        status = self.lib.pd_pack(
            *root.shape,
            root.ctypes.data,
            target.ctypes.data,
            NAMES.index(fmt),
            aliases,
            ct.byref(p),
            ct.byref(size),
        )
        if status == 2:
            return None
        if status:
            raise ValueError(f"Packing failed ({status})")
        try:
            return np.ctypeslib.as_array((ct.c_uint8 * size.value).from_address(p.value)).copy()
        finally:
            self.lib.pd_free(p)

    def unpack(self, root, data):
        check(root)
        if info(data)[0] != root.shape:
            raise ValueError("Mismatched shape")
        out = np.empty_like(root)
        if self.lib.pd_unpack(
            *root.shape, root.ctypes.data, data.ctypes.data, data.size, out.ctypes.data
        ):
            raise ValueError("Invalid compressed data")
        return out
