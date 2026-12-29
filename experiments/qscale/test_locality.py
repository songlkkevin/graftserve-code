"""Independent checks of spatial counts, axis conventions and shuffle formulas."""

import itertools
import unittest

import numpy as np
from locality import LAGS, TILES, measure
from locality_mlp import channels
from locality_report import neighbor, null_variances, tiles
from ulp_layer_profile import concentration


class LocalityTest(unittest.TestCase):
    def test_layer_concentration(self):
        flat = concentration([100] * 40)
        self.assertEqual(flat["best5_start"], 0)
        self.assertEqual(flat["best5_pct"], 12.5)
        self.assertEqual(flat["contiguous_layers_90"], 36)
        self.assertEqual(flat["ranked_layers_50"], 20)
        separated = concentration([3, 2] + [0] * 8 + [4, 2])
        self.assertEqual(separated["best5_start"], 7)
        self.assertEqual(separated["ranked_layers_90"], 4)
        self.assertEqual(separated["contiguous_layers_90"], 12)
        self.assertEqual(separated["contiguous_layers_50"], 2)

    def compare_counts(self, m):
        # Independent dense slices, including rows and 64-bit word boundaries.
        n, d = m.shape
        r = measure(m)
        self.assertEqual(r["small"], int(m.sum()))
        padded = np.pad(m, 1)
        near = (
            padded[1:-1, :-2] | padded[1:-1, 2:] | padded[:-2, 1:-1] | padded[2:, 1:-1]
        )
        self.assertEqual(r["isolated"], np.count_nonzero(m & ~near))
        for axis, x in (("h", m), ("v", m.T)):
            lines = x.sum(axis=1, dtype=np.int64)
            self.assertEqual(
                r[axis + "_within"], sum(int(k) * (int(k) - 1) for k in lines)
            )
            for j, k in enumerate(LAGS):
                left, right = x[:, :-k], x[:, k:]
                self.assertEqual(r[axis + "_pairs"][j], np.count_nonzero(left & right))
                self.assertEqual(r[axis + "_anchors"][j], int(left.sum() + right.sum()))
        for a, b in TILES:
            hits = m.reshape(n // a, a, d // b, b).sum(axis=(1, 3), dtype=np.int64)
            hist = np.bincount(hits.ravel(), minlength=a * b + 1)
            np.testing.assert_array_equal(r[f"{a}x{b}"], hist)

    def test_boundaries(self):
        m = np.zeros((576, 640), dtype=bool)
        m[0, -1] = m[1, 0] = True
        m[14:18, 63:65] = True
        m[31:33, 127:129] = True
        self.assertEqual(measure(m)["isolated"], 2)
        self.compare_counts(m)
        self.compare_counts(~m)

    def test_random(self):
        self.compare_counts(np.random.default_rng(422).random((640, 768)) < 0.06)

    def test_stripes(self):
        x = np.zeros((576, 640), dtype=bool)
        x[::2] = True
        h = {k: np.array([v]) for k, v in measure(x).items()}
        self.assertEqual(neighbor(h, "h", 0)["observed_pct"], 100)
        self.assertEqual(neighbor(h, "h", 0)["line_shuffle_pct"], 100)
        self.assertEqual(neighbor(h, "v", 0)["observed_pct"], 0)
        self.assertEqual(neighbor(h, "v", 1)["observed_pct"], 100)
        self.assertEqual(tiles(h, 16, 32)["p99"], 256)

    def test_shuffle_variances(self):
        x = np.array([[1, 1, 1, 0], [0, 0, 0, 1], [1, 0, 0, 1]], dtype=int)
        n, d = x.shape
        r, c = x.sum(axis=1), x.sum(axis=0)
        for a, b in [(1, 2), (2, 1), (2, 2), (2, 3), (3, 4)]:
            cell, channel = null_variances(
                n, d, x.sum(), r @ (r - 1), c @ (c - 1), a, b
            )
            cell_samples = [
                x.ravel()[list(keys)].sum()
                for keys in itertools.combinations(range(x.size), a * b)
            ]
            channel_samples = [
                x[np.ix_(rr, cc)].sum()
                for rr in itertools.combinations(range(n), a)
                for cc in itertools.combinations(range(d), b)
            ]
            self.assertAlmostEqual(cell, np.var(cell_samples))
            self.assertAlmostEqual(channel, np.var(channel_samples))

    def test_mlp_channels_and_threshold(self):
        a = np.array([[0x3A80, 0xBA7F, 0], [0x3A81, 0xBA80, 0xBF80]], dtype="<u2")
        result = channels({"0.gate": a, "0.up": a, "0.down": a.T}, 0)
        np.testing.assert_array_equal(result, [[2, 0]] * 3)


if __name__ == "__main__":
    unittest.main()
