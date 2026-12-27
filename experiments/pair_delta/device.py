"""Experimental H20 path for exactly one selected variant and the shared root."""

import ctypes as ct
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from base import BASES, encode_base
from delta import HEADER, NAMES, Codec, info
from grades import Bridge, C4Plane, Grid, PairLut, Sparse8
from schemes import AUTO_TABLES
from steps import Steps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels"))
from common.abi import INT, PTR, Item, Problem, _check, _stream


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.pd_run.argtypes = [ct.POINTER(Problem), INT, INT, PTR, ct.POINTER(INT)]
    return lib


class Plugin:
    """Encode once. The same device root may serve any number of target streams."""

    def __init__(self, directory):
        self.codec = Codec(directory / "native.so")
        self.lib = library(directory / "gpu.so")
        self.directory = directory
        self.steps = None
        self.bridge = None
        self.lut_codecs = {}
        self.lut_devices = {}

    def base(self, packer, root, mode):
        return SharedBase(
            root, mode, torch.from_numpy(encode_base(packer, self.codec, root, mode)).cuda()
        )

    def table_stream(self, root, target, name):
        cls = next(cls for cls in (PairLut, Grid, Sparse8, C4Plane) if name in cls.profiles)
        if cls not in self.lut_codecs:
            self.lut_codecs[cls] = cls(self.directory / ("lib" + cls.name + ".so"))
        codec = self.lut_codecs[cls]
        stream, stats = codec.pack(root, target, name)
        return name, stream, stats, codec

    def upload(self, base, target, policy):
        root = base.source
        if (
            policy == "palette_auto"
            or policy in PairLut.profiles + Grid.profiles + Sparse8.profiles + C4Plane.profiles
        ):
            # Pack once, outside all timed regions. Only the selected bytes and
            # the matching launch enter the device bank.
            options = AUTO_TABLES if policy == "palette_auto" else (policy,)
            name, stream, stats, codec = min(
                (self.table_stream(root, target, v) for v in options),
                key=lambda item: item[1].nbytes,
            )
            if not np.array_equal(codec.unpack(root, stream), target):
                raise ValueError("Pair table CPU round trip failed")
            if name not in self.lut_devices:
                self.lut_devices[name] = library(self.directory / (name + "_gpu.so"))
            return Bank(self.lut_devices[name], base, stream, lut=(name, stats))
        if policy == "bridge":
            if self.bridge is None:
                self.bridge = Bridge(self.directory / "libbridge.so")
                self.bridge_device = library(self.directory / "bridge_gpu.so")
            stream, stats = self.bridge.pack(root, target)
            if not np.array_equal(self.bridge.unpack(root, stream), target):
                raise ValueError("Bridge CPU round trip failed")
            return Bank(self.bridge_device, base, stream, bridge=stats)
        if policy == "adaptive":
            if base.mode != "direct12":
                raise ValueError("The adaptive control only supports Direct12")
            if self.steps is None:
                self.steps = Steps(self.directory / "libsteps.so")
                self.control = library(self.directory / "adaptive.so")
            stream, _ = self.steps.pack(root, target)
            if not np.array_equal(self.steps.unpack(root, stream), target):
                raise ValueError("Adaptive CPU round trip failed")
            return Bank(self.control, base, stream, adaptive=True)
        for fmt, copies in policy:
            stream = self.codec.pack(root, target, fmt, copies)
            if stream is not None:
                break
        else:
            raise ValueError("No format fits all packets")
        if not np.array_equal(self.codec.unpack(root, stream), target):
            raise ValueError("CPU round trip failed")
        return Bank(self.lib, base, stream)


class SharedBase:
    def __init__(self, root, mode, data):
        self.source = root
        self.mode = mode
        self.data = data


class Bank:
    def __init__(self, lib, base, stream, adaptive=False, bridge=None, lut=None):
        self.lib = lib
        self.mode = base.mode
        self.base = base.data
        # Hash immutable CPU bytes once, before upload and outside the timed region.
        self.delta_sha256 = hashlib.sha256(stream).hexdigest() if lut is not None else ""
        if lut is not None:
            name, stats = lut
            self.shape, self.format, self.aliases = base.source.shape, name, 0
            width = int(stats[0])
            grid = int(name in Grid.profiles)
            grouped = int(name != "c4plane" and stats[1] == (16 if grid else 4))
            guarded = int(stats[10] > 0)
            self.tag = (
                width
                | (BASES.index(base.mode) << 4)
                | (guarded << 6)
                | (grouped << 7)
                | (grid << 8)
            )
            if name in PairLut.windows:
                tier = sum(int(stats[4]) > x for x in (128, 256, 512))
                if width not in (4, 8, 12) or int(stats[1]) != 1 or guarded != (tier == 3):
                    raise ValueError("Window tier disagrees with encoder")
                self.tag = width | (BASES.index(base.mode) << 4) | (tier << 6)
            self.skip = 0
        elif bridge is not None:
            self.shape, self.format, self.aliases = base.source.shape, "bridge", 0
            width, wide = int(bridge[0]), int(bridge[1])
            guarded = int(bridge[10] > 0)
            self.tag = width | (BASES.index(base.mode) << 3) | (wide << 5) | (guarded << 10)
            self.skip = 0
        elif adaptive:
            self.shape, self.format, self.aliases = base.source.shape, "adaptive", 0
            self.tag, self.skip = 0, 0
        else:
            self.shape, self.format, self.aliases, _ = info(stream)
            self.tag = BASES.index(base.mode) * 8 + NAMES.index(self.format)
            self.skip = HEADER
        self.device = self.base.device
        self.target = torch.from_numpy(stream).to(self.device)
        self.size = self.base.numel() + self.target.numel()

    def restore(self):
        return Command(self, None)()

    def prepare_decode(self, x):
        if x is None:
            raise ValueError("Two BF16 activations required")
        return Command(self, x)


class Command:
    def __init__(self, bank, x):
        self.bank = bank
        self.format = bank.tag
        n, d = bank.shape
        if x is None:
            self.height = 0
            x = [torch.empty(1, d, device=bank.device, dtype=torch.bfloat16) for _ in range(2)]
            self.out = [a.new_empty((n, d)) for a in x]
        else:
            if len(x) != 2 or any(
                a.dtype != torch.bfloat16
                or a.device != bank.device
                or a.ndim != 2
                or not 1 <= len(a) <= 8
                or a.shape[1] != d
                or not a.is_contiguous()
                or a.data_ptr() % 16
                for a in x
            ):
                raise ValueError("Expected two aligned [1..8, D] contiguous CUDA BF16 inputs")
            self.height = 1 << (max(map(len, x)) - 1).bit_length()
            self.out = [a.new_empty((len(a), n)) for a in x]
        self.x = list(x)
        self.p = p = Problem(root=bank.base.data_ptr(), n=n, d=d, k=2, rows=sum(map(len, x)))
        for g, t in enumerate(self.x):
            p.models[g] = Item(None, t.data_ptr(), self.out[g].data_ptr(), len(t), 0)
        p.models[1].delta = bank.target.data_ptr() + bank.skip
        self.scratch = 0
        if self.height:
            plan = (INT * 3)()
            _check(bank.lib.pd_run(ct.byref(p), self.format, self.height, None, plan))
            self.parts, packed, self.shared = plan
            if packed == 2:
                self.aux = torch.empty(
                    (self.parts, 2, self.height, n), device=bank.device, dtype=torch.float32
                )
                self.scratch = self.aux.numel() * 4
                p.partial = self.aux.data_ptr()
            elif packed:
                self.aux = x[0].new_empty((2, self.height, d))
                p.packed_x = self.aux.data_ptr()
                self.scratch = 2 * self.aux.numel()

    def __call__(self):
        stream = _stream(self.bank.device)
        _check(self.bank.lib.pd_run(ct.byref(self.p), self.format, self.height, stream, None))
        return self.out
