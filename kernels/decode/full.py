"""Fixed four-variant Decode, with or without a simultaneous base request."""
import ctypes as ct

from common.abi import Item, Problem, _check, _span, _stream, check_outputs


def tiling(n, k, d=4096, h=8):
    """Return reduction partitions and output width per block on H20."""
    if n == 4096 and k == 5 and h <= 4:
        if d == 4096:
            return 5, 64
        if d == 14336:
            return 4, 16
    if n == 6144:
        return 4, 16
    if n < 24576:
        return (6 if k == 4 else 5), 16
    return 1, (23 if n == 28672 else 20) * 16


def plan(n, ids, rows, d=4096):
    """IDs 1..4 are slots in the offline bank, ID 0 is the optional base."""
    k = len(rows)
    if (k not in (4, 5) or any(type(i) is not int for i in ids)
            or sorted(ids) != list(range(5-k, 5))):
        raise ValueError('Expected variants 1..4 exactly once, optionally with base 0')
    if min(rows) < 1 or max(rows) > 8:
        raise ValueError('Expected 1..8 tokens per model')
    height = 1 << (max(rows)-1).bit_length()
    parts, _ = tiling(n, k, d, height)
    return height, parts, sorted(range(k), key=lambda i: ids[i])


class FullCommand:
    unroll = 2

    def __init__(self, bank, x, out, ids):
        self.bank, self.x = bank, list(x)
        n, d = bank.shape
        k = len(self.x)
        if ids is None:
            ids = list(range(5-k, 5))
        rows = [a.size(0) if a.ndim == 2 else 0 for a in self.x]
        h, self.parts, order = plan(n, ids, rows, d)
        self.ids = tuple(ids)
        self.height = h
        self.use_joint = True
        self.weight_bytes = bank.size
        _, tile = tiling(n, k, d, h)
        self._bind(out, rows, h, order, tile, tile == 16, 4 if tile == 16 else 16)

    def _bind(self, out, rows, h, order, tile, pack, input_alignment):
        import torch
        bank, k = self.bank, len(rows)
        n, d = bank.shape
        self.out = [a.new_empty((m, n)) for a, m in zip(self.x, rows)] if out is None else out
        if len(self.out) != k:
            raise ValueError('Need one output per active model')
        for tensors, width in ((self.x, d), (self.out, n)):
            alignment = input_alignment if tensors is self.x else 4
            for t, m in zip(tensors, rows):
                if (t.shape != (m, width) or t.dtype != torch.bfloat16 or t.device != bank.device
                        or not t.is_contiguous() or t.data_ptr() % alignment):
                    raise ValueError('Expected aligned contiguous BF16 matrices on the weights device')
        check_outputs(map(_span, [bank.data, *self.x]), map(_span, self.out))
        self.packed_x = self.x[0].new_empty((k, h, d)) if pack else None
        self.scratch = 0 if self.packed_x is None else self.packed_x.numel()*2
        ptr = None if self.packed_x is None else self.packed_x.data_ptr()
        self.p = Problem(root=bank.data.data_ptr(), packed_x=ptr,
                         n=n, d=d, k=k, rows=sum(rows), tile_n=tile)
        for g, i in enumerate(order):
            self.p.models[g] = Item(None, self.x[i].data_ptr(), self.out[i].data_ptr(), rows[i], 0)

    def __call__(self):
        _check(self.bank.lib.gs_joint(ct.byref(self.p), self.parts, _stream(self.bank.device)))
        return self.out
