"""Bitwise checks for Direct12 CPU packing and weight recovery."""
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
        for method, target in (('unknown', a), ('r12', a)):
            with self.assertRaises(ValueError):
                self.codec.pack(method, a, target)
        for invalid in (a, a.view('u1'), a.ravel().view('u1')[::2]):
            with self.assertRaises(ValueError):
                self.codec.unpack('r12', a, invalid)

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


if __name__ == '__main__':
    unittest.main()
