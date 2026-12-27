"""Exercise the real CPU Direct12 packer without a model, CUDA or PyTorch."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "experiments/pair_delta")]
from codec.packing import Packer
from directory import SHAPES, LARGE
from fragments import encode, verify, SMALL, EXTENDED, NATURAL, NATIVE_RINGS


class StagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        lib = Path(cls.tmp.name) / "pack.so"
        subprocess.run(
            [
                "c++",
                "-O2",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(ROOT / "kernels/codec/pack.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        cls.packer = Packer(lib)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        # A range contains two 512-value packets and 128 possible escapes.
        # There are five active ranges and two extra directory entries.
        self.a = np.full((16, 320), 0x3B81, dtype="<u2")
        shape = self.a.shape
        for ctx in (
            patch.dict(SHAPES, {shape: (2, 7, 4)}),
            patch.dict(LARGE, {shape: 8}),
            patch.dict(NATIVE_RINGS, {shape: 8}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_cyclic_gate(self):
        from words import pack_root, verify_root

        shape = (96, 64)
        a = np.full(shape, 0x3B81, dtype="<u2")
        with (
            patch("words.GATE", shape),
            patch.dict(SHAPES, {shape: (4, 3, 2)}),
            patch.dict(LARGE, {shape: 4}),
        ):
            for missing in ((), (0, 1, 3, 4, 5)):
                for i in missing:
                    a[i * 16, 0] = 0x3101 + i
                raw, code = pack_root(self.packer, a, cyclic=True)
                self.assertEqual(code, SMALL)
                verify_root(a, raw, code, cyclic=True)
            # The first and fourth stripes share a block. The next
            # corrupted fragment, directory entry or pointer must fail.
            self.assertEqual(int(raw[-16 * 4 :].view("<u2")[0]), 0x3104)
            for byte in (0, 4, 124, 128 + 4, -16, -1):
                broken = raw.copy()
                broken[byte] ^= 1
                with self.assertRaises(ValueError):
                    verify_root(a, broken, code, cyclic=True)
            with self.assertRaises(ValueError):
                verify_root(a, raw, code)
            with self.assertRaises(ValueError):
                pack_root(self.packer, a, mixed=True, cyclic=True)

            # A hypothetical model that fits contiguous groups but
            # overflows the cyclic limit must select the extended ring.
            a.fill(0x3B81)
            a[0, 0] = a[1, 0] = a[48, 0] = 0x3101
            self.assertEqual(pack_root(self.packer, a)[1], SMALL)
            guarded, code = pack_root(self.packer, a, cyclic=True)
            self.assertEqual(code, EXTENDED)
            verify_root(a, guarded, code, cyclic=True)

    def test_pair_words_and_mixed_independent_decode(self):
        from words import pack_root, verify_root

        rng = np.random.default_rng(781)
        self.a[:] = (
            rng.integers(0x3701, 0x3F00, self.a.shape)
            | (rng.integers(2, size=self.a.shape) << 15)
        ).astype("<u2")
        self.a[[0, 2, 4, 6], 0] = [0, 1, 0x8000, 0x7FC5]
        self.a[0, 16] = 0xFFFF
        self.a[0, 80] = 0
        original = self.a.copy()
        for mixed in (False, True):
            packed, mode = pack_root(self.packer, self.a, mixed)
            self.assertEqual(mode, 4 if mixed else 1)
            self.assertTrue(np.array_equal(self.a, original))
            self.assertEqual(
                packed.size,
                128 + (896 if mixed else 768) * 10 + 16 * (2 if mixed else 6),
            )
            verify_root(self.a, packed, mode)
            for off in (0, 4, 128, 128 + 512, -1):
                bad = packed.copy()
                bad[off] ^= 1
                with self.assertRaises(ValueError):
                    verify_root(self.a, bad, mode)
            for bad in (
                packed[:-16],
                packed[:64],
                packed[::2],
                np.append(packed, np.zeros(16, dtype="u1")),
            ):
                with self.assertRaises(ValueError):
                    verify_root(self.a, bad, mode)

    def test_zip_preserves_tags_and_literal_offsets(self):
        from words import zip_tags, unzip_tags

        n = 512 * 5
        v = np.arange((128 + n + 64) // 8, dtype="<u8").view("u1")
        u = zip_tags(v, n)
        self.assertFalse(np.shares_memory(v, u))
        self.assertTrue(np.array_equal(u[:128], v[:128]))
        self.assertTrue(np.array_equal(u[128 + n :], v[128 + n :]))
        for tile in range(5):
            for lane in range(32):
                ix = 128 + tile * 512 + 8 * lane
                jx = 128 + tile * 512 + 16 * lane
                self.assertTrue(np.array_equal(u[jx : jx + 8], v[ix : ix + 8]))
                self.assertTrue(
                    np.array_equal(u[jx + 8 : jx + 16], v[ix + 256 : ix + 264])
                )
        self.assertTrue(np.array_equal(unzip_tags(u, n), v))
        for fn in (zip_tags, unzip_tags):
            for bad, count in (
                (v, 0),
                (v, n - 1),
                (v, n + 512),
                (v[::2], 512),
                (v.view("<u4"), 512),
                (v.reshape(8, -1), 512),
            ):
                with self.assertRaises(ValueError):
                    fn(bad, count)

    def test_both_signs_and_high_bytes(self):
        rng = np.random.default_rng(27)
        self.a[:] = (
            rng.integers(0x3701, 0x3F00, self.a.shape)
            | (rng.integers(2, size=self.a.shape) << 15)
        ).astype("<u2")
        packed, kind = encode(self.packer, self.a)
        self.assertEqual(kind, SMALL)
        verify(self.a, packed, kind)

    def test_exact_boundary_and_ring_wrap(self):
        for i, value in enumerate(
            [0, 0x8000, 1, 0x7F80, 0xFF80, 0x7FC1, 0x36FF, 0x3F00]
        ):
            self.a[i, :1] = value
        self.a[:8, 64] = 0xFFFF
        packed, kind = encode(self.packer, self.a)
        self.assertEqual(kind, EXTENDED)
        verify(self.a, packed, kind)
        self.assertEqual(packed.size, 128 + 3 * self.a.size // 2 + 16 * 16)
        self.a[0, 2] = 0x7FC2
        with self.assertRaises(OverflowError):
            encode(self.packer, self.a)

    def test_zero_low_word_is_literal(self):
        # Even an in-window exponent needs the escape path if all low bytes vanish.
        self.a[[0, 8], :2] = 0x3A00
        packed, kind = encode(self.packer, self.a)
        self.assertEqual(packed.size, 128 + 3 * self.a.size // 2 + 16)
        verify(self.a, packed, kind)

    def test_reject_corrupted_streams(self):
        self.a[0, 0] = 0
        packed, kind = encode(self.packer, self.a)
        for offset in [0, 4, 128 + 4, -1, 128 + 256 + 4]:
            corrupt = packed.copy()
            corrupt[offset] ^= 1
            with self.assertRaises(ValueError):
                verify(self.a, corrupt, kind)
        for stream in [
            packed[1:],
            packed[:-16],
            np.append(packed, np.zeros(16, dtype="u1")),
        ]:
            with self.assertRaises(ValueError):
                verify(self.a, stream, kind)
        with self.assertRaises(ValueError):
            verify(self.a, packed, 5)

    def test_native_range_and_literal_pressure(self):
        # Include both signs, all sixteen exponent codes, and a wrap.
        rng = np.random.default_rng(23)
        self.a[:] = (
            rng.integers(0x3800, 0x4000, self.a.shape)
            | (rng.integers(2, size=self.a.shape) << 15)
        ).astype("<u2")
        self.a[:8, 0] = 0x3781
        self.a[:8, 64] = 0xB7E1
        packed, kind = encode(self.packer, self.a, prefer_native=True)
        self.assertEqual(kind, NATURAL)
        verify(self.a, packed, kind)
        self.assertEqual(packed.size, 128 + self.a.size * 3 // 2 + 16 * 16)
        damaged = packed.copy()
        damaged[128 + 4] ^= 16
        with self.assertRaises(ValueError):
            verify(self.a, damaged, kind)
        # More than eight native literals. The biased range needs none.
        self.a[:] = 0x3781
        normal, kind = encode(self.packer, self.a, prefer_native=True)
        self.assertEqual(kind, SMALL)
        verify(self.a, normal, kind)
        self.assertEqual(normal.tobytes(), encode(self.packer, self.a)[0].tobytes())

    def test_invalid_source(self):
        for a in (self.a[:8], self.a.view("<i2"), self.a[:, ::-1]):
            with self.assertRaises(ValueError):
                encode(self.packer, a)


if __name__ == "__main__":
    unittest.main()
