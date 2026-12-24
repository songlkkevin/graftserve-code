"""Offline Direct12 and U8S packing. Inputs contain row-major BF16 bits."""
import ctypes as ct
from pathlib import Path

import numpy as np

METHOD = {'r12': 32, 'u8s': 8}


def check(a):
    if (not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.dtype('<u2')
            or not a.flags.c_contiguous or any(x <= 0 or x % 16 for x in a.shape)
            or a.size > 2**29):
        raise ValueError("Require a contiguous BF16 bit matrix with dimensions divisible by 16")


class Packer:
    def __init__(self, library):
        lib = self.lib = ct.CDLL(str(Path(library).resolve()))
        ptr, size = ct.c_void_p, ct.c_size_t
        common = [ct.c_int]*3 + [ptr, ptr]
        lib.gs_pack.argtypes = common + [ct.POINTER(ptr), ct.POINTER(size)]
        lib.gs_unpack.argtypes = common + [size, ptr]
        lib.gs_free.argtypes = [ptr]
        lib.gs_free.restype = None

    def pack(self, method, a, b):
        check(a)
        if method == 'u8s':
            check(b)
            if b.shape != a.shape:
                raise ValueError('Different shapes')
        elif method != 'r12' or b is not None:
            raise ValueError('Expected r12 with no target or u8s with a target')
        p, n = ct.c_void_p(), ct.c_size_t()
        rc = self.lib.gs_pack(METHOD[method], *a.shape, a.ctypes.data,
                              None if b is None else b.ctypes.data, ct.byref(p), ct.byref(n))
        if rc:
            raise ValueError(f"Cannot pack {method} ({rc})")
        try:
            return np.ctypeslib.as_array((ct.c_ubyte*n.value).from_address(p.value)).copy()
        finally:
            self.lib.gs_free(p)

    def unpack(self, method, a, stream):
        check(a)
        if method not in METHOD:
            raise ValueError(f'Unknown packed layout {method}')
        if (not isinstance(stream, np.ndarray) or stream.ndim != 1
                or stream.dtype != np.uint8 or not stream.flags.c_contiguous):
            raise ValueError('Expected a contiguous byte stream')
        out = np.empty_like(a)
        rc = self.lib.gs_unpack(METHOD[method], *a.shape, a.ctypes.data, stream.ctypes.data,
                                stream.nbytes, out.ctypes.data)
        if rc:
            raise ValueError(f"Cannot decode {method} ({rc})")
        return out
