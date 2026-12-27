"""One BF16 or Direct12 root and four lossless streams. Selection changes the launch arguments only."""

import ctypes as ct
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(HERE / part)
    for part in (
        "kernels",
        "experiments/qscale",
        "experiments/pair_delta",
        "experiments/q8_gpu/direct12",
    )
]

from base import encode_base
from common.abi import INT, Item, Problem, _check, _span, _stream, check_outputs
from layout import specialization

SHAPES = ((6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288))


def slots(ids):
    ids = tuple(ids)
    if (
        not 2 <= len(ids) <= 5
        or any(type(i) is not int or not 0 <= i <= 4 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(
            "Expected distinct slots in 0..4 and at least two active models"
        )
    return ids


def order(ids):
    """The ABI requires base first. Keep the public input and output order."""
    return sorted(range(len(ids)), key=lambda i: ids[i] != 0)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class U8S:
    """Use the project codec's aligned stream, including its 128-byte header."""

    def __init__(self, native, vector=False):
        from delta import Codec

        self.codec = Codec(native)
        self.vector = vector

    def pack(self, root, target):
        from delta import info

        stream = self.codec.pack(root, target, "u8s")
        if info(stream)[:3] != (root.shape, "u8s", 0):
            raise ValueError("unexpected U8S header")
        return stream, 17 if self.vector else 16

    def unpack(self, root, stream):
        return self.codec.unpack(root, stream)

    def layout(self, root, stream):
        if self.vector:
            # The header and literal indices stay relative to the same byte 128.
            # Only the uint2 tag order changes, once before device upload.
            import numpy as np

            part = stream[128 : 128 + root.size].view(np.uint32)
            transposed = part.reshape(-1, 2, 32, 2).transpose(0, 2, 1, 3)
            part[:] = transposed.copy().ravel()


class Bank:
    """Sole owner of the resident layout. Never keeps reference weights or decoded copies."""

    root_tag = 0

    @classmethod
    def direct12(cls, lib, packer, native, root, variants):
        """Pack once at load time. Every active set uses the same five pointers."""
        codec = U8S(native, vector=True)
        return cls(
            lib,
            None,
            root,
            variants,
            encoders=dict.fromkeys(range(1, 5), codec),
            root_packer=packer,
        )

    @classmethod
    def direct12_c(cls, lib, packer, codec, root, variants, *, mapped=None):
        """Try mapped C independently per matrix when supplied, keeping C on overflow."""
        return cls(
            lib,
            codec,
            root,
            variants,
            root_packer=packer,
            context_c=True,
            mapped=mapped,
        )

    def __init__(
        self,
        lib,
        codec,
        root,
        variants,
        *,
        encoders=None,
        root_packer=None,
        context_c=False,
        mapped=None,
    ):
        import numpy as np
        import torch

        variants = tuple(variants)
        if root.shape not in SHAPES or len(variants) != 4:
            raise ValueError("Expected one Qwen3-8B root and four variants")
        encoders = dict(encoders or {})
        if any(type(i) is not int or not 1 <= i <= 4 for i in encoders):
            raise ValueError("Overrides must identify a variant slot in 1..4")
        self.lib, self.shape = lib, root.shape
        if mapped is not None and not context_c:
            raise ValueError("Mapped C requires the Direct12+C path")
        if context_c and (codec is None or root_packer is None or encoders):
            raise ValueError("Expected one Direct12 packer and a shared C codec")
        if root_packer is None:
            base = encode_base(None, None, root, "bf16")
        else:
            from words import pack_root, verify_root

            if not context_c and (
                set(encoders) != set(range(1, 5))
                or not all(isinstance(e, U8S) and e.vector for e in encoders.values())
            ):
                raise ValueError(
                    "The paired Direct12 bank requires four lane-interleaved U8S streams"
                )
            base, mode = pack_root(root_packer, root, cyclic=True)
            verify_root(root, base, mode, cyclic=True)
            self.root_tag = 8 + mode
        buffers, codes, hashes = [torch.from_numpy(base).cuda()], [0], [digest(base)]
        for slot, target in enumerate(variants, 1):
            encoder = encoders.get(slot, codec)
            if mapped is not None:
                from flat import NoFit
                from mapped import mapped_code

                try:
                    encoded, stats = mapped.pack(root, target)
                except NoFit:
                    encoded, stats = codec.pack(root, target)
                    code = specialization(stats)
                else:
                    encoder = mapped
                    code = mapped_code(stats)
            else:
                encoded, stats = encoder.pack(root, target)
                code = stats if slot in encoders else specialization(stats)
            if not np.array_equal(encoder.unpack(root, encoded), target):
                raise ValueError(("stream round trip", slot))
            if hasattr(encoder, "layout"):
                encoder.layout(root, encoded)
            buffers.append(torch.from_numpy(encoded).cuda())
            codes.append(code)
            hashes.append(digest(encoded))
        self.buffers, self.codes, self.hashes = (
            tuple(buffers),
            tuple(codes),
            tuple(hashes),
        )
        self.device = self.buffers[0].device
        self.sizes = tuple(t.numel() for t in self.buffers)
        self.pointers = tuple(t.data_ptr() for t in self.buffers)
        self.verify()

    def verify(self):
        if tuple(t.data_ptr() for t in self.buffers) != self.pointers:
            raise ValueError("Weight pointer changed")
        for slot, t in enumerate(self.buffers):
            if digest(t.cpu().numpy()) != self.hashes[slot]:
                raise ValueError(("Device weights changed", slot))

    def budget(self, ids, rows):
        """Include all of the root even if slot zero has no request."""
        ids = slots(ids)
        if len(rows) != len(ids) or any(
            type(m) is not int or not 1 <= m <= 8 for m in rows
        ):
            raise ValueError("One row count in 1..8 per active model")
        n, d = self.shape
        base = self.sizes[0]
        delta = sum(self.sizes[i] for i in ids if i)
        io = 2 * sum(rows) * (n + d)
        return {
            "base": base,
            "delta": delta,
            "io": io,
            "resident": sum(self.sizes),
            "q": base + delta + io,
            "qref": 2 * n * d * len(ids) + io,
        }

    def restore(self, ids, tag=0):
        return Command(self, slots(ids), tag, None, None)()

    def prepare_decode(self, x, *, ids, tag=0, out=None):
        return Command(self, slots(ids), tag, tuple(x), out)


class Command:
    def __init__(self, bank, ids, tag, x, out):
        import torch

        n, d = bank.shape
        k = len(ids)
        if type(tag) is not int or not 0 <= tag < 2**31:
            raise ValueError("Invalid schedule")
        self.bank, self.ids, self.tag = bank, ids, tag
        if x is None:
            self.height = 0
            x = [torch.empty((1, d), dtype=torch.bfloat16, device=bank.device)] * k
        else:
            if len(x) != k or any(
                t.device != bank.device
                or t.dtype != torch.bfloat16
                or t.ndim != 2
                or not 1 <= len(t) <= 8
                or t.shape[1] != d
                or not t.is_contiguous()
                or t.data_ptr() % 16
                for t in x
            ):
                raise ValueError(
                    "Expected aligned contiguous CUDA BF16 inputs [1..8,D]"
                )
            self.height = 1 << (max(map(len, x)) - 1).bit_length()
        self.x = x
        shapes = [(len(t), n) if self.height else (n, d) for t in x]
        self.out = (
            list(out)
            if out is not None
            else [t.new_empty(s) for s, t in zip(shapes, x)]
        )
        if len(self.out) != k or any(
            t.device != bank.device
            or t.dtype != torch.bfloat16
            or t.shape != s
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for s, t in zip(shapes, self.out)
        ):
            raise ValueError("Invalid BF16 output buffers")
        check_outputs(map(_span, (*bank.buffers, *x)), map(_span, self.out))
        if tuple(t.data_ptr() for t in bank.buffers) != bank.pointers:
            raise ValueError("Weight pointer changed")
        self.p = p = Problem(
            root=bank.pointers[0],
            n=n,
            d=d,
            k=k,
            rows=sum(map(len, x)),
            order=int(0 in ids),
            tile_n=bank.root_tag,
        )
        for i, j in enumerate(order(ids)):
            slot = ids[j]
            p.models[i] = Item(
                bank.pointers[slot] if slot else None,
                x[j].data_ptr(),
                self.out[j].data_ptr(),
                len(x[j]),
                bank.codes[slot],
            )
        self.scratch = 0
        self._p = ct.byref(p)
        if self.height:
            plan = (INT * 3)()
            _check(bank.lib.pd_run(self._p, tag, self.height, None, plan))
            self.parts, self.kind, self.shared = plan
            if self.parts < 1 or self.kind not in (0, 1, 2):
                raise ValueError(("Invalid workspace plan", list(plan)))
            if self.kind == 2:
                self.aux = x[0].new_empty(
                    (self.parts, k, self.height, n), dtype=torch.float32
                )
                p.partial = self.aux.data_ptr()
            elif self.kind == 1:
                self.aux = x[0].new_empty((k, self.height, d))
                p.packed_x = self.aux.data_ptr()
            if self.kind:
                self.scratch = self.aux.numel() * self.aux.element_size()

    def __call__(self):
        _check(
            self.bank.lib.pd_run(
                self._p, self.tag, self.height, _stream(self.bank.device), None
            )
        )
        return self.out
