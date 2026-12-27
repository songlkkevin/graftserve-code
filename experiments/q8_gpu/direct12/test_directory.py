"""CPU tests for the optional Direct12 prefix. No model, GPU or PyTorch required."""

import unittest
from unittest.mock import patch

import numpy as np
from directory import LARGE, SHAPES, directory_bytes, encode_counts, make_directory


class PrefixTest(unittest.TestCase):
    def test_shapes_and_bounds(self):
        self.assertEqual(sum(map(directory_bytes, SHAPES)), 7424)
        for shape, (step, groups, limit) in SHAPES.items():
            n = shape[0] * shape[1] // 512
            counts = np.zeros(n, dtype="i4")
            first = n * 48
            self.assertTrue(np.all(encode_counts(counts, shape) == first))
            counts[:limit] = 1
            counts[-1] = 1
            offsets = encode_counts(counts, shape)
            self.assertEqual(offsets[0], first)
            self.assertEqual(offsets[1], first + limit)
            self.assertTrue(np.all(offsets[groups:] == first + limit + 1))
            self.assertEqual(offsets.nbytes % 128, 0)
            for i in range(0, n, step):
                begin = first + counts[:i].sum()
                end = begin + counts[i : i + step].sum()
                self.assertEqual(int(offsets[i // step]), begin)
                self.assertEqual(int(offsets[i // step + 1]), end)
                # The index is modulo capacity. Wraparound cannot alias
                # two distinct original fragments within a staged interval.
                self.assertEqual(len(set(range_mod(begin, end, limit))), end - begin)
            counts[0] += 1
            self.assertIsNone(encode_counts(counts, shape))
            for bad in (-1, 65):
                counts[0] = bad
                with self.assertRaises(ValueError):
                    encode_counts(counts, shape)
            for bad in (counts[:-1], counts.astype("f4"), counts.reshape(-1, 32)):
                with self.assertRaises(ValueError):
                    encode_counts(bad, shape)

    def test_guarded(self):
        for shape, limit in LARGE.items():
            n = shape[0] * shape[1] // 512
            values = np.zeros(n, dtype="u1")
            values[: limit // 64] = 64
            self.assertIsNone(encode_counts(values, shape))
            prefix = encode_counts(values, shape, guarded=True)
            self.assertEqual(prefix[1] - prefix[0], limit)
            self.assertEqual(prefix.nbytes, directory_bytes(shape))
            values[limit // 64] = 1
            self.assertIsNone(encode_counts(values, shape, guarded=True))
            values.fill(0)
            self.assertTrue(
                np.array_equal(
                    encode_counts(values, shape),
                    encode_counts(values, shape, guarded=True),
                )
            )

    def test_shifted(self):
        shape = (24576, 4096)
        values = np.zeros(shape[0] * shape[1] // 512, dtype="u1")
        values[640:704] = 64
        values[-1] = 3
        self.assertIsNone(encode_counts(values, shape, guarded=True))
        offsets = encode_counts(values, shape, guarded=True, shifted=True)
        self.assertEqual(offsets.nbytes, 1280)
        self.assertEqual(offsets[2] - offsets[1], 4096)
        self.assertEqual(offsets[308] - offsets[307], 3)
        self.assertTrue(np.all(offsets[308:] == offsets[0] + 4099))
        values[704] = 1
        self.assertIsNone(encode_counts(values, shape, shifted=True))
        with self.assertRaises(ValueError):
            directory_bytes((4096, 4096), shifted=True)

    def test_pool_and_lane_offsets(self):
        shape = (16, 160)
        # A deliberately tiny uneven grid, with two extra groups in the tail.
        with patch.dict(SHAPES, {shape: (2, 5, 8)}):
            packets = 5
            entries = [(0, 0, 31), (0, 1, 0), (1, 0, 2), (3, 1, 15), (4, 1, 6)]
            first = packets * 48
            packed = np.ones((first + len(entries)) * 16, dtype="u1")
            words = packed.view("<u4")
            for j, (packet, half, lane) in enumerate(entries):
                idx = 192 * packet + 4 * lane + 2 * half
                words[idx : idx + 2] = [0, first + j - lane]
            before = packed.copy()
            prefix = make_directory(packed, shape)
            np.testing.assert_array_equal(
                prefix[:6], first + np.array([0, 3, 4, 5, 5, 5])
            )
            np.testing.assert_array_equal(packed, before)
            for bad in (packed[:-16], packed[1:], np.pad(packed, (0, 16)), words):
                with self.assertRaises(ValueError):
                    make_directory(bad, shape)
            words[4 * 31 + 1] += 1
            with self.assertRaisesRegex(ValueError, "noncanonical|Noncanonical"):
                make_directory(packed, shape)


def range_mod(begin, end, limit):
    return (i % limit for i in range(begin, end))


if __name__ == "__main__":
    unittest.main()
