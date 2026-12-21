import csv
import hashlib
import itertools
import json
import math
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import benchmark as bench
import report


class CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        so = Path(tmp.name) / "codec.so"
        subprocess.run(["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fPIC",
                        "-shared", str(Path(__file__).with_name("codec.cpp")), "-o", str(so)], check=True)
        cls.codec = bench.Codec(so)

    def test_all_patterns_and_uniform_ans(self):
        w = np.arange(65536, dtype="<u2")
        ulp, _, bitx = self.codec.measure(w * 0, w)
        self.assertEqual(bitx, 2 * (8192 + 2 * 260 + w.size))
        self.assertEqual(ulp, bitx)
        self.assertEqual(self.codec.measure(w, w * 0)[2], bitx)
        with self.assertRaises(ValueError):
            self.codec.measure(w, w[:-1])

    def test_tile_directory_exceptions_and_ans_tail(self):
        for n in (1, 254, 255, 256, 257, 2 * 32768 + 7):
            w = np.zeros(n, dtype="<u2")
            tiles, tail = divmod(n, 256)
            header = 16 + 4 + 37 * (tiles + bool(tail))
            stream = 8192 + 260 * (n // 32768) + n % 32768
            self.assertEqual(self.codec.measure(w, w), (2 * stream, header, 2 * stream))
            self.assertEqual(self.codec.measure(w, w ^ 65535)[1],
                             header + 3 * n + tiles + (tail == 255))

    def test_c4_independent_bit_budget(self):
        rng = np.random.default_rng(42)
        for limit in (4, 17, 68, 257, 512, 65536):
            z = rng.integers(0, limit, size=256 * 16, dtype=np.int32)
            # Synthesize BF16 target bits from independently generated ZigZag codes.
            delta = (z >> 1) ^ -(z & 1)
            target = np.where(delta < 0, 32767 - delta, delta).astype("<u2")
            modes = []
            for u, v in ((0, 4), (0, 8), (2, 6), (4, 8)):
                out = z >= (1 << u) + (1 << v)
                widths = np.where(out, 0, np.where(z < 1 << u, u, v))
                bits = widths.reshape(-1, 256).sum(axis=1)
                count = out.reshape(-1, 256).sum(axis=1)
                size = 20 + (37 + (bits + 7) // 8 + count * 3 + (count >= 255)).sum()
                modes.append((bits.sum() + 24 * count.sum(), size))
            expected = min(modes, key=lambda m: m[0])[1]
            self.assertEqual(self.codec.measure(target * 0, target)[1], expected)


class InputTests(unittest.TestCase):
    def test_manifest_and_shape_coverage(self):
        for family, layers, n in (("qwen3", 36, 8190735360), ("llama", 32, 8030261248)):
            models = bench.MODELS[family]
            self.assertEqual(len(models), 5)
            self.assertEqual(len({m["repo"] for m in models.values()}), 5)
            self.assertFalse(any(k.endswith(("-base", "-r1")) for k in models))
            shapes = bench.expected_shapes(family)
            self.assertEqual(sum(math.prod(s) for s in shapes.values()), n)
            self.assertEqual(sum(len(s) == 2 for s in shapes.values()), 7 * layers + 2)

    def test_shard_verification_and_weighted_rates(self):
        shapes = {"q": (2, 3), "o": (2, 2), bench.SPECIAL[0]: (4, 2), "norm": (2,)}
        entries, pos = {}, 0
        for key, shape in shapes.items():
            end = pos + math.prod(shape) * 2
            entries[key] = dict(shape=shape, dtype="BF16", data_offsets=[pos, end])
            pos = end
        hdr = json.dumps(entries).encode()
        blob = len(hdr).to_bytes(8, "little") + hdr + bytes(pos)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test.safetensors").write_bytes(blob)
            meta = {"test.safetensors": dict(size=len(blob), sha256=hashlib.sha256(blob).hexdigest())}
            data = bench.load_shards(root, meta, shapes)
            (root / "bad").write_bytes(blob[:-1] + b"1")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bench.load_shards(root, {"bad": meta["test.safetensors"]}, shapes)

            class Stub:
                def measure(self, a, b):
                    return (1, 2, 3)

            rows = list(bench.evaluate({"a": data, "b": data}, shapes, Stub(), 1))
            self.assertEqual([r[:2] for r in rows], [("a", "b"), ("b", "a")])
            self.assertEqual(rows[0][2:], (8*7/20, 8*10/20, 8*13/20, 8*2/10, 8*4/10, 8*6/10))


class LayoutTests(unittest.TestCase):
    def test_two_hop_can_win_on_other_data(self):
        costs = dict.fromkeys(itertools.permutations("ABC", 2), 1)
        costs["A", "C"] = 5
        self.assertEqual(sorted(report.two_hop_costs("ABC", costs)), [-3, 1, 1, 1, 5, 5])

    def test_exact_counts_and_directed_costs(self):
        nodes = "ABCDE"
        counts = Counter(k for k, _, _ in report.layouts(nodes))
        self.assertEqual(counts, {"star": 5, "chain": 120, "branch": 500})
        costs = dict.fromkeys(itertools.permutations(nodes, 2), 20)
        for edge in ("AB", "BC", "CD", "DE"):
            costs[tuple(edge)] = 1
        costs["C", "B"] = 0  # A cycle with B->C cannot be part of a rooted tree.
        best = report.best_layouts(nodes, costs)
        self.assertEqual(best["chain"][:2], (4, "A"))
        self.assertGreater(best["star"][0], 4)
        self.assertGreater(best["branch"][0], 4)

    def test_rate_table_rejects_duplicates_gaps_and_asymmetric_xor(self):
        cols = [f"{s}_{m}_bpw" for s in ("whole", "linear") for m in bench.METHODS]
        rows = [[k, a, b, *([5] * 6)] for k, names in bench.MODELS.items()
                for a, b in itertools.permutations(names, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rates.csv"
            def read(data):
                with p.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["family", "reference", "target", *cols])
                    writer.writerows(data)
                return report.read_rates(p)
            self.assertEqual(len(read(rows)["qwen3"]), 20)
            for invalid in (rows[1:], rows + rows[:1], [rows[0][:-1] + [6], *rows[1:]]):
                with self.assertRaises(ValueError):
                    read(invalid)


if __name__ == "__main__":
    unittest.main()
