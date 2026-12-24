"""Bitwise checks for the two CPU codecs used by the H20 kernels."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from codec.packing import Packer


class PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(__file__).resolve().parents[1] / "codec"
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        so = Path(tmp.name) / "pack.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-fPIC", "-shared", str(src/"pack.cpp"), "-o", str(so)], check=True)
        cls.codec = Packer(so)

    def test_mma_operand_order(self):
        # Exercise the lane permutation independently of the reverse permutation.
        base = np.arange(32*32, dtype='<u2').reshape(32, 32) + 0x3800
        stream = self.codec.pack('r12', base, None)
        low = stream[:base.size].reshape(4, 32, 8)
        self.assertEqual(low[0, 0].tolist(), [0, 1, 0, 1, 8, 9, 8, 9])
        self.assertEqual(low[3, 31].tolist(), [246, 247, 246, 247, 254, 255, 254, 255])
        high = stream[base.size:].reshape(4, 32, 4)
        self.assertEqual(high[0, 0].tolist(), [0, 0, 17, 17])
        self.assertEqual(high[3, 31].tolist(), [34, 34, 51, 51])

    def test_invalid_arguments(self):
        a = np.zeros((16, 32), dtype='<u2')
        for invalid in (a[:15], a.T, a[:, :0], a.astype('f2'), a[0]):
            with self.assertRaises(ValueError):
                self.codec.pack('r12', invalid, None)
        for method, target in (('unknown', a), ('r12', a), ('u8s', None), ('u8s', a[:8])):
            with self.assertRaises(ValueError):
                self.codec.pack(method, a, target)
        for invalid in (a, a.view('u1'), a.ravel().view('u1')[::2]):
            with self.assertRaises(ValueError):
                self.codec.unpack('r12', a, invalid)

    def test_all_bf16_words(self):
        root = np.arange(65536, dtype='<u2').reshape(16, 4096)
        zero = np.zeros_like(root)
        for a, b in ((root, zero), (zero, root), (root, root), (root, root^65535)):
            stream = self.codec.pack('u8s', a, b)
            np.testing.assert_array_equal(self.codec.unpack('u8s', a, stream), b)
            for invalid in (stream[:-1], np.append(stream, np.uint8(0))):
                with self.assertRaises(ValueError):
                    self.codec.unpack('u8s', a, invalid)

    def test_signed_byte_boundaries_and_cross_sign_escapes(self):
        a = np.full((16, 16), 0xbe00, dtype='<u2')
        b = a.copy()
        b[0, :2] = [0xbd80, 0xbe7f]  # -128 and +127 with a negative base
        b[1, 0] = 0xbe80
        b[3, 2] = 0x3e00
        b[7, 6] = 0xbd7f
        stream = self.codec.pack('u8s', a, b)
        self.assertEqual(len(stream), 256+3*8)
        np.testing.assert_array_equal(self.codec.unpack('u8s', a, stream), b)
        # All four biased bytes are zero. Their tag is reserved for a pointer.
        b[:] = 0xbd80
        stream = self.codec.pack('u8s', a, b)
        self.assertEqual(len(stream), 3*a.size)
        np.testing.assert_array_equal(self.codec.unpack('u8s', a, stream), b)

    def test_twelve_bit_root_signs_exponent_escapes_and_zero_tag(self):
        grid = np.arange(65536, dtype='<u2').reshape(128, 512)
        common = (grid & 0x87ff) | 0x3800
        for base in (common, grid, grid*0, np.full_like(grid, 0x3800)):
            stream = self.codec.pack('r12', base, None)
            np.testing.assert_array_equal(self.codec.unpack('r12', base^65535, stream), base)
            for invalid in (stream[:-1], np.append(stream, np.uint8(0))):
                with self.assertRaises(ValueError):
                    self.codec.unpack('r12', base, invalid)
        safe = common | 0x1
        self.assertEqual(len(self.codec.pack('r12', safe, None)), 3*safe.size//2)
        safe[0, 0] = 0x37ff
        safe[0, 1] = 0x4000
        stream = self.codec.pack('r12', safe, None)
        self.assertEqual(len(stream), 3*safe.size//2+16)
        stream[4:8] = 0
        with self.assertRaises(ValueError):
            self.codec.unpack('r12', safe, stream)

    def test_half_fragment_pointer(self):
        a = np.full((16, 16), 0x3fa0, dtype='<u2')
        b = a.copy()
        b[0, 0] = 0xc040
        b[8, 0] = 0xff80  # same four-value escape
        b[8, 8] = 0x4100  # other four-value escape
        stream = self.codec.pack('u8s', a, b)
        self.assertEqual(len(stream), 256+16)
        np.testing.assert_array_equal(self.codec.unpack('u8s', a, stream), b)
        for i in (0, 4):
            bad = stream.copy()
            bad[i:i+4] = 0
            with self.assertRaises(ValueError):
                self.codec.unpack('u8s', a, bad)

    def test_four_value_escapes_follow_load_instruction_order(self):
        a = np.full((16, 16), 0x3c00, dtype='<u2')
        b = a ^ 0x8000
        stream = self.codec.pack('u8s', a, b)
        words = stream[:256].view('<u4').reshape(32, 2)
        np.testing.assert_array_equal(words[:, 0], np.arange(32)+32)
        np.testing.assert_array_equal(words[:, 1], np.arange(32)+64)
        np.testing.assert_array_equal(self.codec.unpack('u8s', a, stream), b)


if __name__ == '__main__':
    unittest.main()
