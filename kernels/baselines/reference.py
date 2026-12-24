"""Independent Direct12 and same-order dense reference commands."""
import ctypes as ct

from common.abi import Item, Problem, _span, check_outputs


def dense_reference(engine, weights, x, parts):
    """Outside timing only. Align the last dense partition using trailing zeroes."""
    pad = -weights[0].shape[1] % (32 * parts)
    if not pad:
        return engine.dense(weights, x, 1, parts)
    from torch.nn.functional import pad as zero_pad
    padded = [zero_pad(w, (0, pad)) for w in weights]
    inputs = [t.new_zeros((t.shape[0], t.shape[1]+pad)) for t in x]
    command = engine.dense(padded, inputs, 1, parts)

    def reference():
        # The caller may change X in place between graph replays.
        for src, dst in zip(x, inputs):
            dst[:, :-pad].copy_(src)
        return command()

    return reference


class Command:
    """Hold every buffer referenced by a captured dense or Direct12 launch."""
    def __init__(self, engine, method, weights, x, shape, parts=1, out=None, *, dump=False):
        import torch
        n, d = shape
        k = len(weights)
        if not 1 <= k <= 8 or len(x) != k:
            raise ValueError('Expected one input per model (1..8)')
        if n <= 0 or d <= 0 or n % 16 or parts < 1 or d % (16*parts) or n*d > 2**29:
            raise ValueError('Unsupported split or projection shape')
        rows = [a.size(0) if a.ndim == 2 else 0 for a in x]
        if any(a.shape != (m, d) or not 1 <= m <= 32 for m, a in zip(rows, x)):
            raise ValueError('Expected [1..32, D] inputs')
        self.engine, self.method, self.weights, self.x = engine, method, weights, x
        self.dump, self.group = dump, 1
        direct = method == 'direct12'
        height = next(h for h in (1, 8, 16, 32) if h >= max(rows))
        steps = 8 if height <= 8 else 4
        self.block = direct and not dump and d % (64*steps) == 0 and n//16 <= 65535
        self.unroll = steps if self.block else 0
        self.parts = parts = 4 if self.block else parts

        shapes = [(n, d) if dump else (m, n) for m in rows]
        self.out = out if out is not None else [a.new_empty(s) for a, s in zip(x, shapes)]
        if len(self.out) != k or any(t.shape != s for t, s in zip(self.out, shapes)):
            raise ValueError('Wrong output shape')
        for t in [*self.out, *x]:
            if (t.device != engine.device or t.dtype != torch.bfloat16
                    or not t.is_contiguous() or t.data_ptr() % 4):
                raise ValueError('Expected aligned contiguous BF16 inputs/outputs on the weights device')
        check_outputs(map(_span, [*weights, *x]), map(_span, self.out))

        self.partial = self.packed_x = None
        if self.block and height > 1:
            self.packed_x = x[0].new_empty((k, height, d))
        if parts > 1 and not dump and not self.block:
            if parts*sum(rows)*n >= 2**31:
                raise ValueError('Split workspace index overflow')
            self.partial = x[0].new_empty((parts, sum(rows), n), dtype=torch.float32)
        # Only the second grid dimension has a 65,535-block limit.
        order = engine.order
        if (n//16*parts+3)//4 > 65535:
            order &= ~1
        self.p = Problem(partial=None if self.partial is None else self.partial.data_ptr(),
                         packed_x=None if self.packed_x is None else self.packed_x.data_ptr(),
                         n=n, d=d, k=k, rows=sum(rows), order=order, tile_n=16)
        offset = 0
        for i, (w, a, y, m) in enumerate(zip(weights, x, self.out, rows)):
            self.p.models[i] = Item(w.data_ptr(), a.data_ptr(), y.data_ptr(), m, offset)
            offset += m

    @property
    def scratch(self):
        return sum(a.numel()*a.element_size() for a in (self.partial, self.packed_x) if a is not None)

    def __call__(self):
        import torch
        st = torch.cuda.current_stream().cuda_stream
        if self.method == 'cublas':
            rc = self.engine.lib.gs_cublas(ct.byref(self.p), st)
        else:
            rc = self.engine.lib.gs_reference(ct.byref(self.p), self.method == 'direct12',
                                              self.parts, self.dump, self.block, st)
        if rc:
            raise RuntimeError(f'{self.method} launch status {rc}')
        return self.out


class Independent:
    """An independent Direct12 buffer per model, including the base."""
    def __init__(self, engine, shape, root, streams):
        self.engine, self.shape = engine, shape
        self.root, self.streams = root, streams

    def select(self, ids):
        """Zero-based target indices. -1 aliases the independent base."""
        ids = tuple(ids)
        if any(i < -1 or i >= len(self.streams) for i in ids):
            raise ValueError('Invalid Direct12 slot')
        return Independent(self.engine, self.shape, self.root,
                      [self.root if i == -1 else self.streams[i] for i in ids])

    @property
    def sizes(self):
        return [s.numel() for s in self.streams]

    @property
    def size(self):
        # A selected Direct12 command reads only its active streams.
        return sum(self.sizes)

    def prepare_decode(self, x, out=None):
        return Command(self.engine, 'direct12', self.streams, x, self.shape, out=out)

    def restore(self, group=1, parts=1):
        """Export independent weights for bitwise checking outside timed regions."""
        import torch
        if group != 1:
            raise ValueError('Expected independent Direct12 streams')
        dummy = torch.empty((1, self.shape[1]), device=self.engine.device, dtype=torch.bfloat16)
        return Command(self.engine, 'direct12', self.streams, [dummy]*len(self.streams),
                       self.shape, parts, dump=True)()
