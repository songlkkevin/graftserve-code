"""Public Decode API. Choose the compute path once and replay on the same bank."""
import ctypes as ct
from pathlib import Path

from baselines.reference import Command, Independent
from codec.layout import JointLayout
from codec.packing import Packer
from common.abi import INT, PTR, Problem
from decode.full import FullCommand
from decode.selective import SelectiveCommand


def bf16(a):
    import torch
    return torch.from_numpy(a.view('<i2')).to('cuda').view(torch.bfloat16)


def active_slots(ids, count):
    """Keep the caller's order. The four-input default runs all four variants."""
    if ids is None:
        if count == 1:
            ids = (0,)
        elif count in (4, 5):
            ids = range(5-count, 5)
        else:
            raise ValueError('Supply explicit slot IDs for a partial set of variants')
    ids = tuple(ids)
    if (not 1 <= count <= 5 or count != len(ids)
            or any(type(i) is not int or not 0 <= i <= 4 for i in ids)
            or len(set(ids)) != count):
        raise ValueError('Expected one distinct integer slot in 0..4 per input')
    if 0 not in ids and count != 4:
        raise ValueError('Without base 0, all four variant slots must be active')
    return ids


class DecodeBank(JointLayout):
    def __init__(self, streams):
        super().__init__(streams)
        self.lib.gs_joint.argtypes = [ct.POINTER(Problem), INT, PTR]

    def prepare_decode(self, x, out=None, *, ids=None):
        """Prepare one reusable projection. Slots 1..4 follow the model packing order."""
        ids = active_slots(ids, len(x))
        # Selective also queries the CUDA planner for specialized five-model
        # shapes. It falls back to FullCommand on the same bank when appropriate.
        command = SelectiveCommand if 0 in ids else FullCommand
        return command(self, x, out, ids)

    def prepare_full(self, x, out=None, *, ids=None):
        """Force the fixed four-variant kernel for controlled benchmarks."""
        return FullCommand(self, x, out, ids)


class Streams:
    """Transient GPU buffers used during conversion and for byte accounting."""
    def __init__(self, engine, shape, root, streams):
        self.engine, self.shape = engine, shape
        self.root, self.streams = root, streams
        self.sizes = [s.numel() for s in streams]
        self.size = root.numel() + sum(self.sizes)

    def joint(self):
        return DecodeBank(self)


class Engine:
    def __init__(self, build=Path('build'), order=0):
        import torch
        self.build = Path(build).resolve()
        self.order = order
        self.device = torch.device('cuda', torch.cuda.current_device())
        self.packer = Packer(self.build/'pack.so')
        self.lib = ct.CDLL(str(self.build/'decode.so'))
        self.lib.gs_reference.argtypes = [ct.POINTER(Problem), INT, INT, INT, INT, PTR]
        self.lib.gs_cublas.argtypes = [ct.POINTER(Problem), PTR]

    def _upload(self, codec, base, target=None):
        import torch
        return torch.from_numpy(self.packer.pack(codec, base, target)).to(self.device)

    def pack(self, base, variants):
        """Pack BF16 bit matrices once. Variants are target weights, not precomputed differences."""
        if len(variants) != 4:
            raise ValueError('Expected four variant weight matrices')
        return self.pack_streams(base, variants).joint()

    def pack_streams(self, base, variants):
        """Expose the intermediate streams for offline conversion benchmarks."""
        root = self._upload('r12', base)
        streams = [self._upload('u8s', base, b) for b in variants]
        return Streams(self, base.shape, root, streams)

    def pack_independent(self, base, variants):
        """Pack a separate Direct12 baseline, with no cross-model sharing."""
        variants = tuple(variants)
        if any(b.shape != base.shape for b in variants):
            raise ValueError('Direct12 weight dimensions must agree')
        root = self._upload('r12', base)
        streams = [self._upload('r12', b) for b in variants]
        return Independent(self, base.shape, root, streams)

    def dense(self, weights, x, group=1, parts=1, cublas=False, out=None):
        import torch
        if group != 1 or (cublas and parts != 1):
            raise ValueError('Dense controls run independently, cuBLAS chooses its own splits')
        if not weights or any(w.ndim != 2 or w.shape != weights[0].shape or w.dtype != torch.bfloat16
                              or w.device != self.device or not w.is_contiguous() or w.data_ptr() % 4
                              for w in weights):
            raise ValueError('Need equal aligned contiguous GPU BF16 weights')
        return Command(self, 'cublas' if cublas else 'dense', weights, x, weights[0].shape, parts, out)
