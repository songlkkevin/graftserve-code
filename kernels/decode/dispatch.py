"""Pack independent Direct12 streams and prepare reusable projection commands."""
import ctypes as ct
from pathlib import Path

from baselines.reference import Command, Independent
from codec.packing import Packer
from common.abi import INT, PTR, Problem


def bf16(a):
    import torch
    return torch.from_numpy(a.view('<i2')).to('cuda').view(torch.bfloat16)


class Engine:
    def __init__(self, build=Path('build'), order=0):
        import torch
        self.build = Path(build).resolve()
        self.order = order
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.packer = Packer(self.build/'pack.so')
        self.lib = ct.CDLL(str(self.build/'decode.so'))
        self.lib.gs_reference.argtypes = [ct.POINTER(Problem), INT, INT, INT, INT, PTR]

    def _upload(self, codec, base):
        import torch
        return torch.from_numpy(self.packer.pack(codec, base)).to(self.device)

    def pack_independent(self, base, variants):
        """Pack a separate Direct12 baseline, with no cross-model sharing."""
        variants = tuple(variants)
        if any(b.shape != base.shape for b in variants):
            raise ValueError('Direct12 weight dimensions must agree')
        root = self._upload('r12', base)
        streams = [self._upload('r12', b) for b in variants]
        return Independent(self, base.shape, root, streams)

    def dense(self, weights, x, parts=1, out=None):
        """Same-order BF16 MMA reference for bitwise checks."""
        import torch
        if not weights or any(w.ndim != 2 or w.shape != weights[0].shape or w.dtype != torch.bfloat16
                              or w.device != self.device or not w.is_contiguous() or w.data_ptr() % 4
                              for w in weights):
            raise ValueError('Need equal aligned contiguous GPU BF16 weights')
        return Command(self, 'dense', weights, x, weights[0].shape, parts, out)
