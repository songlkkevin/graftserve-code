"""Offline Direct12 + four U8S streams, interleaved into one resident bank."""
import ctypes as ct

from common.abi import PTR, Problem, _check, _stream


def layout(n, d, root, deltas):
    """Return each literal region's (source start, destination start, byte count)."""
    if (n <= 0 or n % 16 or len(deltas) != 4
            or not (d == 4096 or (n == 4096 and d in (12288, 14336)))):
        raise ValueError('Expected four variants with D=4096 or a supported Down projection')
    z = n*d
    if root + sum(deltas) >= 2**31:
        raise ValueError('U8S 28-bit indices require a joint buffer below 2 GiB')
    dst = z*11//2
    regions = []
    for i, length in enumerate([root, *deltas]):
        src = z if i else z*3//2
        step = 8 if i else 16
        if not 0 <= length-src <= 2*z or (length-src) % step:
            raise ValueError('Invalid literal region size or alignment')
        regions.append((src, dst, length-src))
        dst += length-src
    return regions


class JointLayout:
    """Offline conversion. Only data and scalar descriptors survive the conversion."""
    def __init__(self, bank):
        import torch
        self.device = bank.engine.device
        streams = [bank.root, *bank.streams]
        for s in streams:
            if (s is None or s.device != self.device or s.dtype != torch.uint8
                    or s.ndim != 1 or not s.is_contiguous() or s.data_ptr() % 8):
                raise ValueError('Expected aligned contiguous U8S streams on one GPU')
        self.shape = n, d = bank.shape
        self.sizes = (bank.root.numel(), *bank.sizes)
        self.build = bank.engine.build
        regions = layout(n, d, self.sizes[0], self.sizes[1:])
        path = bank.engine.build / 'joint.so'
        if not path.is_file():
            raise ValueError('Build the H20 joint kernel with make joint')
        self.lib = lib = ct.CDLL(str(path))
        lib.gs_interleave.argtypes = [ct.POINTER(Problem), PTR, PTR]
        lib.gs_joint_restore.argtypes = [ct.POINTER(Problem), PTR]
        st = _stream(self.device)
        self.data = bank.root.new_empty(bank.size)
        src = Problem(root=bank.root.data_ptr(), n=n, d=d, k=4)
        for i, (buf, (start, dest, count)) in enumerate(zip(streams, regions)):
            # The caller can release the source layout after interleaving.
            buf.record_stream(torch.cuda.current_stream(self.device))
            if count:
                self.data[dest:dest+count].copy_(buf[start:])
            if i:
                src.models[i-1].delta = buf.data_ptr()
                src.models[i-1].offset = (dest-start)//8
        _check(lib.gs_interleave(ct.byref(src), self.data.data_ptr(), st))

    @property
    def size(self):
        return self.data.numel()

    def restore(self):
        """Diagnostic export only. Order is base, then the four variant slots."""
        import torch
        n, d = self.shape
        p = Problem(root=self.data.data_ptr(), n=n, d=d, k=5)
        out = [torch.empty(self.shape, device=self.device, dtype=torch.bfloat16) for _ in range(5)]
        for i, y in enumerate(out):
            p.models[i].y = y.data_ptr()
        _check(self.lib.gs_joint_restore(ct.byref(p), _stream(self.device)))
        return out
