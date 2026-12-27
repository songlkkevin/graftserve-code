"""Test the shared layout with real packers, no PyTorch or GPU required."""

import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/q8_gpu/multi"))
from bank_multi import U8S, Bank, order
from codec.packing import Packer
from test_multi import Tensor

from directory import LARGE, SHAPES, directory_bytes
from fragments import capacity
from words import pack_root, zip_tags


class Buffer(Tensor):
    def __init__(self, array):
        super().__init__(array.shape, 1)
        self.array = array.copy()

    def cuda(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def inverse(shape, mode, base, deltas):
    """Simulate uint4 payload loads, literal staging and packed integer adds."""
    n, d = shape
    step, ctas, _ = SHAPES[shape]
    cap = capacity(shape, mode)
    start = directory_bytes(shape)
    off = base[:start].view("<u4")
    payload = base[start:]
    result = [np.empty(shape, dtype="<u2") for _ in range(1 + len(deltas))]
    for packet in range(n * d // 512):
        stripe, col = divmod(packet, d // 32)
        cta = stripe % ctas if not mode else packet // step
        pool = {}
        for i in range(int(off[cta]), int(off[cta + 1])):
            addr = (i - int(off[cta]) if not mode else i % cap) * 16
            pool[addr] = payload[i * 16 : i * 16 + 16].view("<u4")
        pos = packet * 768
        for lane in range(32):
            for half in range(2):
                ix = lane * 2 + half
                lo = payload[pos + 8 * ix : pos + 8 * ix + 8]
                h = int(payload[pos + 512 + 4 * ix : pos + 516 + 4 * ix].view("<u4")[0])
                if not lo[:4].any():
                    r = pool[int(lo[4:].view("<u4")[0])]
                else:
                    high = [
                        (v & 0x87878787) + 0x37373737 for v in (h, (h >> 4) | (h << 28))
                    ]
                    r = (
                        lo.astype("<u2")
                        + (np.array(high, dtype="<u4").view("u1").astype("<u2") << 8)
                    ).view("<u4")
                values = [r]
                for delta in deltas:
                    begin = 128 + packet * 512 + 8 * ix
                    tag = delta[begin : begin + 8]
                    z = (
                        r
                        + tag[::2].astype("<u4")
                        + (tag[1::2].astype("<u4") << 16)
                        - np.uint32(0x800080)
                    )
                    for j, t in enumerate(tag.view("<u4")):
                        if t < (1 << 28):
                            at = 128 + int(t) * 8
                            z[2 * j : 2 * j + 2] = delta[at : at + 8].view("<u4")
                    values.append(z)
                for i, words in enumerate(values):
                    for j in range(4):
                        y = stripe * 16 + lane // 4 + 8 * (j % 2)
                        x = col * 32 + half * 16 + 2 * (lane % 4) + 8 * (j // 2)
                        result[i][y, x : x + 2] = words.view("<u2")[2 * j : 2 * j + 2]
    return result


class OneBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.native = Path(cls.temp.name) / "pair.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-I" + str(ROOT / "kernels"),
                str(ROOT / "kernels/codec/pack.cpp"),
                "-I" + str(ROOT / "experiments/pair_delta"),
                str(ROOT / "experiments/pair_delta/codec.cpp"),
                str(ROOT / "experiments/q8_gpu/c/codec.cpp"),
                str(ROOT / "experiments/q8_gpu/direct12/mapped.cpp"),
                "-o",
                str(cls.native),
            ],
            check=True,
        )
        cls.packer = Packer(cls.native)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def pd_run(self, _p, tag, h, stream, plan):
        # Stand-in for the plan request. check_subsets.py tests the CUDA library.
        self.assertIn(h, (1, 2, 4, 8))
        plan[:] = 1, 0, 1024
        return 0

    def test_mapped_bank_multiple_variants(self):
        from grades import TierCodec

        from mapped import Mapped

        class NativeC(TierCodec):
            name = "abc"
            fields = tuple(range(32))

        shape = (96, 64)
        rng = np.random.default_rng(18861)
        root = rng.integers(0x3901, 0x3C00, shape, dtype="<u2")
        root[1::2] |= 0x8000
        variants = [(root + j).astype("<u2") for j in (1, 2, 3, 4)]
        # The first and last packets of two different variants cannot fit
        # the 32 literal slots. The others must stay in the narrow format.
        variants[1][:16, :32:2] ^= np.uint16(0x8000)
        variants[3][-16:, -32::2] ^= np.uint16(0x8000)
        mapped, fallback = Mapped(self.native), NativeC(self.native)
        fake = SimpleNamespace(empty=Tensor, from_numpy=Buffer, bfloat16=2, float32=4)
        with (
            patch.dict(sys.modules, torch=fake),
            patch("bank_multi.SHAPES", (shape,)),
            patch("words.GATE", shape),
            patch.dict(SHAPES, {shape: (4, 3, 2)}),
            patch.dict(LARGE, {shape: 8}),
            patch("words.pack_root", wraps=pack_root) as pack,
            patch.object(mapped, "pack", wraps=mapped.pack) as attempt,
            patch.object(fallback, "pack", wraps=fallback.pack) as retry,
        ):
            b = Bank.direct12_c(
                self, self.packer, fallback, root, variants, mapped=mapped
            )
            self.assertEqual(b.codes[1::2], (208, 208))
            self.assertTrue(all(c in (8, 9) for c in b.codes[2::2]))
            addresses = b.pointers
            for n in (2, 3, 4):
                for subset in itertools.permutations(range(1, 5), n):
                    for ids in (subset, (*subset, 0)):
                        rows = [1, 8, 4, 3, 5][: len(ids)]
                        tokens = [Tensor((r, shape[1])) for r in rows]
                        cmd = b.prepare_decode(tokens, ids=ids)
                        self.assertEqual(cmd.p.root, addresses[0])
                        for i, j in enumerate(order(ids)):
                            item = cmd.p.models[i]
                            self.assertEqual(
                                item.delta, addresses[ids[j]] if ids[j] else None
                            )
                            self.assertEqual(item.offset, b.codes[ids[j]])
                            self.assertEqual(item.rows, rows[j])
                            self.assertEqual(item.y, cmd.out[j].addr)
                        expected = b.sizes[0] + sum(b.sizes[j] for j in subset)
                        expected += 2 * sum(rows) * sum(shape)
                        self.assertEqual(b.budget(ids, rows)["q"], expected)
            b.verify()
            self.assertEqual(
                (pack.call_count, attempt.call_count, retry.call_count), (1, 4, 2)
            )
            with (
                patch.object(mapped, "pack", side_effect=ValueError("invalid data")),
                self.assertRaisesRegex(ValueError, "invalid data"),
            ):
                Bank.direct12_c(
                    self, self.packer, fallback, root, variants, mapped=mapped
                )
            self.assertEqual(retry.call_count, 2)

    def test_one_packing_all_orders(self):
        shape = (96, 64)
        rng = np.random.default_rng(10832)
        fake = SimpleNamespace(empty=Tensor, from_numpy=Buffer, bfloat16=2, float32=4)
        for mode in (0, 1):
            a = rng.integers(0x3901, 0x3C00, shape, dtype="<u2")
            a[1::2] |= 0x8000
            a[0, 0] = 0x3101
            a[-1, -1] = 0
            if mode:
                a[0, 2:8:2] = [0x7F80, 0x7FC0, 0x8000]
            variants = [
                (a + rng.integers(-j, j + 1, shape)).astype("<u2")
                for j in (3, 12, 64, 128)
            ]
            for j, v in enumerate(variants):
                v[::11, j::7] ^= 0x8000
            with (
                patch.dict(sys.modules, torch=fake),
                patch("bank_multi.SHAPES", (shape,)),
                patch("words.GATE", shape),
                patch.dict(SHAPES, {shape: (4, 3, 2)}),
                patch.dict(LARGE, {shape: 8}),
                patch("words.pack_root", wraps=pack_root) as pack,
                patch.object(U8S, "pack", autospec=True, side_effect=U8S.pack) as delta,
            ):
                b = Bank.direct12(self, self.packer, self.native, a, variants)
                self.assertEqual(b.root_tag, 8 + mode)
                raw = [t.numpy() for t in b.buffers]
                recovered = inverse(shape, mode, raw[0], raw[1:])
                for ref, value in zip([a, *variants], recovered):
                    np.testing.assert_array_equal(ref, value)
                codec = U8S(self.native)
                for j, target in enumerate(variants):
                    stream = codec.codec.pack(a, target, "u8s")
                    np.testing.assert_array_equal(raw[j + 1], zip_tags(stream, a.size))
                self.assertEqual(b.codes, (0, 17, 17, 17, 17))
                for k in range(2, 6):
                    for ids in itertools.permutations(range(5), k):
                        tokens = [Tensor((1 + i, shape[1])) for i in range(k)]
                        cmd = b.prepare_decode(tokens, ids=ids)
                        self.assertEqual(
                            (cmd.p.root, cmd.p.tile_n), (b.pointers[0], 8 + mode)
                        )
                        for i, j in enumerate(order(ids)):
                            self.assertEqual(
                                cmd.p.models[i].delta,
                                b.pointers[ids[j]] if ids[j] else None,
                            )
                            self.assertEqual(cmd.p.models[i].y, cmd.out[j].addr)
                b.verify()
                self.assertEqual((pack.call_count, delta.call_count), (1, 4))
                raw[-1][-1] ^= 1
                with self.assertRaises(ValueError):
                    b.verify()


if __name__ == "__main__":
    unittest.main()
