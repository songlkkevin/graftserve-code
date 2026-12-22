"""Offline packing, independent of CUDA. All inputs contain raw BF16 bits."""
import ctypes as ct
from pathlib import Path

import numpy as np

METHOD = {'root':0, 'c4':1, 'ans':2, 'u8':3, 'u8p':4, 'ans1':5, 'u8v':6, 'ans2':7, 'u8s':8,
          'ans4':9, 'ans8':10, 'ans8r':12, 'a8':13, 'r12':32, 'anchor':64}

PACK_CODE = {**METHOD, **{f'u{bits}s':128+bits for bits in range(4,12) if bits!=8}, 'u8sc':152}


def check(a):
    if (not isinstance(a,np.ndarray) or a.ndim != 2 or a.dtype != np.dtype('<u2') or not a.flags.c_contiguous
            or any(x <= 0 or x % 16 for x in a.shape) or a.size > 2**29):
        raise ValueError("Require a contiguous BF16 bit matrix with dimensions divisible by 16")


class Packer:
    def __init__(self, library):
        lib = self.lib = ct.CDLL(str(Path(library).resolve()))
        ptr, size = ct.c_void_p, ct.c_size_t
        common = [ct.c_int]*3 + [ptr, ptr]
        lib.gs_pack.argtypes = common + [ct.POINTER(ptr),ct.POINTER(size)]
        lib.gs_unpack.argtypes = common + [size,ptr]
        lib.gs_free.argtypes = [ptr]
        lib.gs_free.restype = None

    def root(self,a):
        return self.pack('root',a,None)

    def choose_streams(self,base,targets):
        """Choose one layout for all variants of this projection before upload.

        Both layouts keep the same Direct12 base. Equal sizes prefer sharing.
        None refers to the base and never contributes a second buffer.
        """
        check(base)
        targets=list(targets)
        deltas=[None if b is None else self.pack('u8s',base,b) for b in targets]
        size=sum(s.nbytes for s in deltas if s is not None)
        count=sum(s is not None for s in deltas)
        if size>count*base.size*3//2:
            direct=[None if b is None else self.pack('r12',b,None) for b in targets]
            if sum(s.nbytes for s in direct if s is not None)<size:
                return 'direct12',direct
        return 'u8s',deltas

    def pack(self,method,a,b):
        check(a)
        if method not in ('root','r12','anchor'):
            check(b)
            if b.shape != a.shape:
                raise ValueError('Different shapes')
        p, n = ct.c_void_p(), ct.c_size_t()
        rc = self.lib.gs_pack(PACK_CODE[method], *a.shape, a.ctypes.data,
                              None if b is None else b.ctypes.data, ct.byref(p),ct.byref(n))
        if rc:
            raise ValueError(f"Cannot pack {method} ({rc})")
        try:
            return np.ctypeslib.as_array((ct.c_ubyte*n.value).from_address(p.value)).copy()
        finally:
            self.lib.gs_free(p)

    def unpack(self,method,a,stream):
        check(a)
        if stream.ndim != 1 or stream.dtype!=np.uint8 or not stream.flags.c_contiguous:
            raise ValueError('Expected a contiguous byte stream')
        out = np.empty_like(a)
        rc = self.lib.gs_unpack(PACK_CODE[method], *a.shape, a.ctypes.data, stream.ctypes.data,
                                stream.nbytes, out.ctypes.data)
        if rc:
            raise ValueError(f"Cannot decode {method} ({rc})")
        return out
