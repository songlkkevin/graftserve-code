"""Base plus selected U8S slots from the unmodified joint buffer."""
import ctypes as ct
from functools import lru_cache

from joint import JointCommand, _stream


def selection(ids, rows):
    """Canonicalize the descriptors only. No tensor is permuted or copied."""
    if (len(ids) != len(rows) or not 1 <= len(ids) <= 5
            or any(type(i) is not int or not 0 <= i <= 4 for i in ids)
            or 0 not in ids or len(set(ids)) != len(ids)):
        raise ValueError('Expected base 0 with optional distinct variants from 1..4')
    if any(type(m) is not int or not 1 <= m <= 8 for m in rows):
        raise ValueError('Expected 1..8 tokens per model')
    return 1 << (max(rows)-1).bit_length(), sorted(range(len(ids)), key=ids.__getitem__)


class _Plan(ct.Structure):
    _fields_ = [(key, ct.c_int) for key in ('parts', 'stripes', 'pack', 'alignment', 'prefetch')]


@lru_cache(maxsize=None)
def _library(path):
    from engine import INT, PTR, Problem
    if not path.is_file():
        raise ValueError('Build the selective H20 kernels with make subset')
    lib = ct.CDLL(str(path))
    lib.gs_subset.argtypes = [ct.POINTER(Problem), INT, PTR, ct.POINTER(_Plan)]
    return lib


class SubsetCommand(JointCommand):
    def __init__(self, bank, x, out, ids):
        from engine import Problem
        self.bank, self.x = bank, list(x)
        if ids is None:
            raise ValueError('Supply one slot per active model')
        self.ids = tuple(ids)
        rows = [a.size(0) if a.ndim == 2 else 0 for a in self.x]
        h, order = selection(self.ids, rows)
        self.height = h
        self.weight_bytes = sum(bank.sizes[i] for i in self.ids)
        self.lib = lib = _library((bank.build / 'subset.so').resolve())
        n, d = bank.shape
        info = _Plan()
        problem = Problem(n=n, d=d, k=len(rows))
        for g, i in enumerate(order):
            problem.models[g].rows = rows[i]
        rc = lib.gs_subset(ct.byref(problem), h, None, ct.byref(info))
        self.use_joint = rc == -6 and len(rows) == 5
        if self.use_joint:
            # v8 shares this exact resident bank, with fixed slot offsets.
            super().__init__(bank, self.x, out, self.ids)
            return
        if rc:
            raise ValueError(f'Unsupported subset shape {bank.shape}, k={len(rows)}, height={h}')
        self.parts, self.unroll = info.parts, info.prefetch
        self._bind(out, rows, h, order, info.stripes*16, info.pack, info.alignment)
        for g, i in enumerate(order[1:], 1):
            slot = self.ids[i]
            # Each 16x32 packet holds 512 low bytes, 256 high bytes and four 512-byte tag arrays.
            self.p.models[g].delta = self.p.root + 768 + 512*(slot-1)
            self.p.models[g].offset = slot

    def __call__(self):
        if self.use_joint:
            return super().__call__()
        rc = self.lib.gs_subset(ct.byref(self.p), self.height, _stream(self.bank.device), None)
        if rc:
            raise RuntimeError(f'Subset kernel launch status {rc}')
        return self.out
