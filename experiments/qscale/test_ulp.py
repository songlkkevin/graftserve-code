"""Small CPU checks for the qscale ULP histogram and pooling conventions."""

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from layout import GROUPS, matrix
from ulp_magnitude import MAG, SMALL, summary, vectors
from ulp_report import buckets, describe
from ulp_scan import (
    SHAPE,
    ZERO,
    absolute,
    counter,
    load_counts,
    load_magnitude,
    quantiles,
    scan_one,
)


class TestULP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as work:
            so = Path(work) / "ulp.so"
            src = Path(__file__).with_name("ulp.cpp")
            subprocess.run(
                ["c++", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)],
                check=True,
            )
            cls.count = staticmethod(counter(so))
            cls.magnitude = staticmethod(counter(so, by_magnitude=True))

    def test_every_pattern(self):
        # Positive and negative zero are neighbours. Distances do not wrap.
        def rank(x):
            x = x.astype(np.int64)
            return np.where(x < 32768, x, 32767 - x)

        a = np.arange(65536, dtype=np.uint16)
        b = np.random.default_rng(15).permutation(a)
        row = ((a < 32768) != (b < 32768)).astype(int)
        row[(np.maximum(a % 32768, b % 32768) >= 32640)] = 2
        expected = np.zeros(SHAPE, np.int64)
        np.add.at(expected, (row, ZERO + rank(b) - rank(a)), 1)
        np.testing.assert_array_equal(self.count(a, b), expected)
        np.testing.assert_array_equal(self.count(b, a), expected[:, ::-1])
        valid = row != 2
        d = np.abs(rank(b) - rank(a))[valid]
        bits = np.searchsorted(1 << np.arange(16), d, side="right")
        joint = self.magnitude(a, b)
        ref = np.zeros_like(joint)
        keys = (a[valid] % 32768, row[valid], bits)
        np.add.at(ref[..., 0], keys, 1)
        np.add.at(ref[..., 1], keys, d)
        np.testing.assert_array_equal(joint, ref)

    def test_small_base_large_distance(self):
        # 0x3a80 encodes 2^-10. Exactly 127 ULP and exactly 2^-10 are excluded.
        a = np.array([0x3A7F, 0x3A80, 0xBA7F, 0xBA80, 0x3A7F, 0, 0x7F80], "<u2")
        b = np.array([0x39FF, 0x3A00, 0x3A7F, 0x3A80, 0x3A00, 0x8000, 0], "<u2")
        h = self.magnitude(a, b)
        self.assertEqual(h[..., 0].sum(), 6)
        self.assertEqual(h[:0x3A80, ..., 0].sum(), 4)
        self.assertEqual(h[:, :, 8:, 0].sum(), 4)
        self.assertEqual(h[:0x3A80, :, 8:, 0].sum(), 2)
        self.assertEqual(h[:0x3A80, 0, 8:, 1].sum(), 128)
        self.assertEqual(h[:0x3A80, 1, 8:, 1].sum(), 2 * 0x3A7F + 1)

    def test_tail_coverage_and_incidence(self):
        self.assertEqual(MAG[SMALL], 2**-10)
        a = np.array([0, SMALL - 1, SMALL, SMALL, SMALL, SMALL, SMALL], "<u2")
        b = np.array(
            [1024, SMALL - 129, SMALL + 128, SMALL, SMALL, SMALL, SMALL], "<u2"
        )
        s = summary(vectors(self.magnitude(a, b)))
        self.assertAlmostEqual(s["coverage_gt127_pct"], 200 / 3)
        self.assertEqual(s["gt127_given_small_pct"], 100)
        self.assertEqual(s["gt127_given_rest_pct"], 20)
        self.assertEqual(s["coverage_ulp_gt1023_pct"], 100)
        self.assertAlmostEqual(s["coverage_ulp_sum_pct"], 100 * 1152 / 1280)
        self.assertEqual(s["abs_base_given_gt127_p90"], 2**-10)

    def test_boundaries(self):
        a = np.array([0x8000, 0xBF80, 0xFF7F, 0x7F80, 0, 0x7FC0], "<u2")
        b = np.array([0, 0xBF81, 0x7F7F, 0, 0, 0x7FC0], "<u2")
        h = self.count(a, b)
        self.assertEqual(h[1, ZERO + 1], 1)
        self.assertEqual(h[0, ZERO - 1], 1)
        self.assertEqual(h[1, ZERO + 65279], 1)
        self.assertEqual(h[2].sum(), 2)
        distances = absolute(h[:2].sum(axis=0))
        self.assertEqual(distances[0], 1)
        self.assertEqual(distances[1], 2)
        self.assertEqual(quantiles(distances)["p50"], 1)
        self.assertEqual(quantiles(distances)["max"], 65279)

    def test_pooled_nearest_rank(self):
        a = np.array([5, 4, 0, 1], np.int64) * 10**10
        self.assertEqual(quantiles(a)["p50"], 0)
        self.assertEqual(quantiles(a)["p90"], 1)
        a[0] -= 1
        self.assertEqual(quantiles(a)["p50"], 1)
        self.assertEqual(quantiles(a)["p90"], 3)

    def test_bins_and_nonfinite(self):
        h = np.zeros(SHAPE, np.int64)
        h[0, ZERO] = 10
        h[0, ZERO - 127] = 5
        h[0, ZERO + 128] = 3
        h[1, ZERO - 1024] = 2
        h[2, ZERO + 12] = 1000
        summary = describe(h)
        self.assertEqual(summary["finite"], 20)
        self.assertEqual(summary["gt127_pct"], 25)
        self.assertEqual(summary["flip_share_gt127_pct"], 40)
        self.assertEqual(summary["flip_share_gt1023_pct"], 100)
        self.assertEqual(summary["abs_p90"], 128)
        rows = list(buckets(h))
        self.assertEqual(sum(r["count"] for r in rows), 20)
        self.assertEqual(sum(r["negative"] for r in rows), 7)
        self.assertEqual(sum(r["positive"] for r in rows), 3)
        self.assertEqual(rows[-1]["cdf_pct"], 100)
        self.assertEqual(next(r["count"] for r in rows if r["hi"] == 127), 5)

    def test_scan_and_reload(self):
        base = {
            f"0.{p}": np.full((2, 2), 0x3F80, "<u2")
            for parts in GROUPS.values()
            for p in parts
        }
        ft = {k: v + 1 for k, v in base.items()}
        rows = []
        for g in GROUPS:
            a, b = matrix(base, 0, g), matrix(ft, 0, g)
            rows.append(
                {
                    "layer": "0",
                    "group": g,
                    "elements": str(a.size),
                    "changed": str(a.size),
                    "root_sha256": hashlib.sha256(a).hexdigest(),
                    "target_sha256": hashlib.sha256(b).hexdigest(),
                    "ulp_p50": "1",
                    "ulp_p90": "1",
                    "ulp_p99": "1",
                    "ulp_p999": "1",
                    "ulp_max": "1",
                }
            )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "s01.csv"
            scan_one(rows, base, ft, self.count, path)
            h = sum(load_counts(path, rows).values())
            self.assertEqual(h[0, ZERO + 1], 28)
            scan_one(rows, base, ft, self.count, path, self.magnitude)
            joint, matrices = load_magnitude(path, rows)
            self.assertEqual(joint[0x3F80, 0, 1, 0], 28)
            self.assertEqual(matrices[0, 127, 0, 1, 1], 12)
            ft["0.k"][0, 0] += 1
            with self.assertRaises(ValueError):
                scan_one(rows, base, ft, self.count, path)


if __name__ == "__main__":
    unittest.main()
