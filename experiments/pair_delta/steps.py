import ctypes as ct
from pathlib import Path

import numpy as np

METHODS = ("ordered", "subtract", "xor", "fold", "absolute")


class Steps:
    def __init__(self, path):
        self.lib = l = ct.CDLL(str(Path(path).resolve()))
        ptr, integer = ct.c_void_p, ct.c_int
        l.encode_steps.argtypes = [
            ptr,
            ptr,
            integer,
            integer,
            integer,
            integer,
            ptr,
            ct.POINTER(ptr),
            ct.POINTER(ct.c_size_t),
        ]
        l.decode_steps.argtypes = [ptr, ct.c_size_t, ptr, ptr, integer, integer]
        l.free_steps.argtypes = [ptr]
        l.free_steps.restype = None

    def pack(self, a, b, chosen=-1, extra=8):
        if a.shape != b.shape or any(
            x.ndim != 2 or x.dtype != np.uint16 or not x.flags.c_contiguous for x in (a, b)
        ):
            raise ValueError("Expected matching BF16 bit matrices")
        st = np.zeros(16, dtype=np.uint64)
        p, sz = ct.c_void_p(), ct.c_size_t()
        rc = self.lib.encode_steps(
            a.ctypes.data,
            b.ctypes.data,
            *a.shape,
            chosen,
            extra,
            st.ctypes.data,
            ct.byref(p),
            ct.byref(sz),
        )
        if rc:
            raise ValueError(("pack failed", rc))
        try:
            return np.ctypeslib.as_array((ct.c_uint8 * sz.value).from_address(p.value)).copy(), st
        finally:
            self.lib.free_steps(p)

    def unpack(self, a, data):
        if (
            a.ndim != 2
            or a.dtype != np.uint16
            or not a.flags.c_contiguous
            or data.dtype != np.uint8
            or data.ndim != 1
            or not data.flags.c_contiguous
            or data.ctypes.data % 4
        ):
            raise ValueError("Invalid input")
        b = np.empty_like(a)
        if self.lib.decode_steps(
            data.ctypes.data, data.size, a.ctypes.data, b.ctypes.data, *a.shape
        ):
            raise ValueError("unpack failed")
        return b


def test(path):
    s = Steps(path)
    rng = np.random.default_rng(531)
    for a in [
        np.arange(65536, dtype="u2").reshape(64, 1024),
        rng.integers(0, 65536, size=(16, 32), dtype="u2"),
        rng.integers(14700, 16100, size=(512, 512), dtype="u2"),
        np.zeros((16, 128), dtype="u2"),
    ]:
        for b in [
            a,
            a ^ np.uint16(32768),
            a + rng.integers(-4, 5, size=a.shape, dtype="i2").view("u2"),
            rng.integers(0, 65536, size=a.shape, dtype="u2"),
        ]:
            for method in [-1] if a.size == 65536 else range(-1, 5):
                data, st = s.pack(a, b, method)
                assert np.array_equal(s.unpack(a, data), b), (a.shape, method)
                assert sum(st[6:11]) == a.size
                try:
                    s.unpack(a, data[:-1])
                    raise RuntimeError()
                except ValueError:
                    pass
    print("steps tests OK")


if __name__ == "__main__":
    import sys

    test(sys.argv[1])
