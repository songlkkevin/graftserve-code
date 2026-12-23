"""Single-GPU bindings for the joint bank and its three reference operators."""
import ctypes as ct
from pathlib import Path

import torch

from joint import Joint, check_outputs, _span
from packing import Packer

PTR, INT = ct.c_void_p, ct.c_int


class Item(ct.Structure):
    _fields_ = [('delta', PTR), ('x', PTR), ('y', PTR), ('rows', INT), ('offset', INT)]


class Problem(ct.Structure):
    _fields_ = [('root', PTR), ('partial', PTR), ('packed_x', PTR),
                ('n', INT), ('d', INT), ('k', INT), ('rows', INT), ('order', INT),
                ('tile_n', INT), ('models', Item*8)]


def bf16(a):
    return torch.from_numpy(a.view('<i2')).to('cuda').view(torch.bfloat16)


class Command:
    """Hold every buffer referenced by a captured dense or Direct12 launch."""
    def __init__(self, engine, method, weights, x, shape, parts=1, out=None, *, dump=False):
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
        st = torch.cuda.current_stream().cuda_stream
        if self.method == 'cublas':
            rc = self.engine.lib.gs_cublas(ct.byref(self.p), st)
        else:
            rc = self.engine.lib.gs_reference(ct.byref(self.p), self.method == 'direct12',
                                              self.parts, self.dump, self.block, st)
        if rc:
            raise RuntimeError(f'{self.method} launch status {rc}')
        return self.out


class Packed:
    """Offline streams for Joint conversion or the independent Direct12 control."""
    def __init__(self, engine, method, shape, root, streams):
        self.engine, self.method, self.shape = engine, method, shape
        self.root, self.streams = root, streams

    def select(self, ids):
        """Zero-based target indices. -1 aliases the independent base."""
        if self.method != 'direct12':
            raise ValueError('Select U8S slots on the joint bank')
        ids = tuple(ids)
        if any(i < -1 or i >= len(self.streams) for i in ids):
            raise ValueError('Invalid Direct12 slot')
        return Packed(self.engine, self.method, self.shape, self.root,
                      [self.root if i == -1 else self.streams[i] for i in ids])

    @property
    def sizes(self):
        return [s.numel() for s in self.streams]

    @property
    def size(self):
        # A selected Direct12 command reads only its active streams.
        return sum(self.sizes) + (self.root.numel() if self.method == 'u8s' else 0)

    def joint(self):
        return Joint(self)

    def prepare_decode(self, x, out=None):
        if self.method != 'direct12':
            raise ValueError('Convert U8S streams using joint() before decoding')
        return Command(self.engine, self.method, self.streams, x, self.shape, out=out)

    def restore(self, group=1, parts=1):
        """Export independent weights for bitwise checking outside timed regions."""
        if self.method != 'direct12' or group != 1:
            raise ValueError('Expected independent Direct12 streams')
        dummy = torch.empty((1, self.shape[1]), device=self.engine.device, dtype=torch.bfloat16)
        return Command(self.engine, self.method, self.streams, [dummy]*len(self.streams),
                       self.shape, parts, dump=True)()


class Engine:
    def __init__(self, build=Path('build'), order=0):
        self.build = Path(build).resolve()
        self.order = order
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.packer = Packer(self.build/'pack.so')
        self.lib = ct.CDLL(str(self.build/'decode.so'))
        self.lib.gs_reference.argtypes = [ct.POINTER(Problem), INT, INT, INT, INT, PTR]
        self.lib.gs_cublas.argtypes = [ct.POINTER(Problem), PTR]

    def pack(self, method, a, targets, r12=False):
        if (method, r12) not in (('direct12', False), ('u8s', True)):
            raise ValueError('Expected independent Direct12 or U8S with r12=True')

        def upload(codec, base, target=None):
            return torch.from_numpy(self.packer.pack(codec, base, target)).to(self.device)

        targets = tuple(targets)
        root = upload('r12', a)
        if method == 'direct12':
            if any(b is not None and b.shape != a.shape for b in targets):
                raise ValueError('Direct12 weight dimensions must agree')
            streams = [root if b is None else upload('r12', b) for b in targets]
        else:
            streams = [upload('u8s', a, b) for b in targets]
        return Packed(self, method, a.shape, root, streams)

    def dense(self, weights, x, group=1, parts=1, cublas=False, out=None):
        if group != 1 or (cublas and parts != 1):
            raise ValueError('Dense controls run independently, cuBLAS chooses its own splits')
        if not weights or any(w.ndim != 2 or w.shape != weights[0].shape or w.dtype != torch.bfloat16
                              or w.device != self.device or not w.is_contiguous() or w.data_ptr() % 4
                              for w in weights):
            raise ValueError('Need equal aligned contiguous GPU BF16 weights')
        return Command(self, 'cublas' if cublas else 'dense', weights, x, weights[0].shape, parts, out)
