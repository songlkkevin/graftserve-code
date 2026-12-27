"""No PyTorch or GPU needed. Exercise the real ABI and slot/traffic bookkeeping."""

import itertools
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from bank_multi import Bank, Command, U8S, order, slots
from bench_multi import requests, row_counts, permutation_probes


class Tensor:
    """No allocations. Each span is separated from others by 1 GiB."""

    addresses = itertools.count(1 << 30, 1 << 30)

    def __init__(self, shape, dtype=2, device=0):
        self.shape, self.ndim = shape, len(shape)
        self.dtype, self.device = dtype, device
        self.addr = next(self.addresses)

    def data_ptr(self):
        return self.addr

    def element_size(self):
        return self.dtype

    def is_contiguous(self):
        return True

    def numel(self):
        return math.prod(self.shape)

    def new_empty(self, shape, dtype=None):
        return Tensor(shape, dtype or self.dtype, self.device)

    def __len__(self):
        return self.shape[0]


class MultiTest(unittest.TestCase):
    def setUp(self):
        fake = SimpleNamespace(bfloat16=2, float32=4, empty=Tensor)
        fake_torch = patch.dict(sys.modules, torch=fake)
        fake_torch.start()
        self.addCleanup(fake_torch.stop)
        self.bank = b = Bank.__new__(Bank)
        b.lib = self
        b.device = 0
        b.shape = (4096, 4096)
        b.sizes = (2 * math.prod(b.shape), 512, 768, 1024, 896)
        b.buffers = tuple(Tensor((n,), 1) for n in b.sizes)
        b.pointers = tuple(t.data_ptr() for t in b.buffers)
        b.codes = (0, 8, 137, 169, 136)
        self.plans = 0

    def pd_run(self, _p, tag, height, stream, plan):
        self.assertIn(height, (1, 2, 4, 8))
        self.assertIsNone(stream)
        self.plans += 1
        plan[:] = [4, tag, 19200]
        return 0

    def test_abi_every_permutation(self):
        b = self.bank
        original = b.pointers
        n, d = b.shape
        for k in range(2, 6):
            for ids in itertools.permutations(range(5), k):
                rows = [2 * i + 1 if i < 4 else 8 for i in range(k)]
                x = [Tensor((r, d)) for r in rows]
                cmd = b.prepare_decode(x, ids=ids)
                self.assertEqual(cmd.p.root, original[0])
                self.assertEqual(cmd.p.order, int(0 in ids))
                self.assertEqual(cmd.p.k, k)
                self.assertEqual(cmd.p.rows, sum(rows))
                self.assertEqual(cmd.scratch, 0)
                self.assertEqual(cmd.parts, 4)
                self.assertEqual(cmd.shared, 19200)
                for i, j in enumerate(order(ids)):
                    slot = ids[j]
                    if slot == 0:
                        self.assertEqual(i, 0)
                    item = cmd.p.models[i]
                    self.assertEqual(item.x, x[j].addr)
                    self.assertEqual(item.y, cmd.out[j].addr)
                    self.assertEqual(item.rows, rows[j])
                    self.assertEqual(item.offset, b.codes[slot])
                    self.assertEqual(item.delta, original[slot] if slot else None)
                budget = b.budget(ids, rows)
                io = 2 * sum(rows) * (n + d)
                self.assertEqual(budget["qref"], k * n * d * 2 + io)
                active = set(ids) | {0}
                self.assertEqual(budget["q"], sum(b.sizes[i] for i in active) + io)
                self.assertEqual(budget["resident"], sum(b.sizes))
                self.assertEqual(b.pointers, original)
        self.assertEqual(self.plans, 320)

    def test_scratch_and_restore(self):
        b = self.bank
        n, d = b.shape
        ids = (4, 0, 3, 2)
        x = [Tensor((3, d)) for _ in ids]
        pack = b.prepare_decode(x, ids=ids, tag=1)
        self.assertEqual(pack.aux.shape, (4, 4, d))
        self.assertEqual(pack.p.packed_x, pack.aux.addr)
        self.assertEqual(pack.scratch, 4 * 4 * d * 2)
        split = b.prepare_decode(x, ids=ids, tag=2)
        self.assertEqual(split.aux.shape, (4, 4, 4, n))
        self.assertEqual(split.p.partial, split.aux.addr)
        self.assertEqual(split.scratch, 4 * 4 * 4 * n * 4)
        restore = Command(b, ids, 0, None, None)
        self.assertEqual(restore.height, 0)
        self.assertEqual([t.shape for t in restore.out], [(n, d)] * len(ids))
        self.assertEqual(self.plans, 2)

    def test_gate_permutation_coverage(self):
        coverage = set()
        for case, probes in permutation_probes(True):
            self.assertNotEqual(case[0], "0")
            self.assertEqual(case.count("0"), 1)
            coverage.add("".join(sorted(case)))
            self.assertEqual(tuple(probes), ("1", "8", "1,8", "8,1"))
            for req in probes:
                self.assertIn(max(row_counts(req, len(case))), (1, 8))
        self.assertEqual(coverage, set(requests(["base"])))
        self.assertEqual(len(list(permutation_probes(False))), 8)

    def test_cases(self):
        self.assertEqual(len(requests(["all"])), 22)
        self.assertEqual(len(requests(["base"])), 11)
        self.assertEqual(len(requests(["variants"])), 11)
        self.assertEqual(requests(["403", "21"]), ["403", "21"])
        self.assertEqual(row_counts("8", 3), [8, 8, 8])
        self.assertEqual(row_counts("1,8", 4), [1, 8, 8, 8])
        self.assertEqual(row_counts("3,1,7", 3), [3, 1, 7])
        for invalid in ("0", "8,9", "3,4,5,1"):
            with self.assertRaises(ValueError):
                row_counts(invalid, 3)
        for invalid in ((), (1,), (1, True), (0, 4, 4), (2, -1), (5, 3)):
            with self.assertRaises(ValueError):
                slots(invalid)
        with self.assertRaises(ValueError):
            requests(["all", "12"])

    def test_one_pack_per_slot(self):
        class Storage(Tensor):
            def __init__(self, a):
                super().__init__(a.shape, 1)
                self.a = a.copy()

            def cuda(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.a

        class Codec:
            calls = 0

            def pack(self, root, target):
                self.calls += 1
                return (target - root).view("u1").ravel(), [8, 0, 0, 0, 0, 0, 0, 64]

            @staticmethod
            def unpack(root, encoded):
                return root + encoded.view("<u2").reshape(root.shape)

        root = np.arange(512, dtype="<u2").reshape(16, 32)
        variants = [root + i for i in range(1, 5)]
        codec = Codec()
        with (
            patch("bank_multi.SHAPES", [root.shape]),
            patch.object(sys.modules["torch"], "from_numpy", Storage, create=True),
        ):
            bank = Bank(self, codec, root, variants)
        before = bank.pointers
        for case in requests(["all"]):
            ids = tuple(map(int, case))
            bank.prepare_decode([Tensor((1, 32)) for _ in ids], ids=ids)
        self.assertEqual(codec.calls, 4)
        self.assertEqual(bank.pointers, before)
        self.assertEqual(bank.codes, (0, 136, 136, 136, 136))
        bank.verify()
        bank.buffers[2].a[0] ^= 1
        with self.assertRaises(ValueError):
            bank.verify()

    def test_negative(self):
        b = self.bank
        x = Tensor((1, 4096))
        for args in (
            [x],
            [x, Tensor((9, 4096))],
            [x, Tensor((1, 8192))],
            [x, Tensor(x.shape, 4)],
        ):
            with self.assertRaises(ValueError):
                b.prepare_decode(args, ids=(3, 4))
        y = Tensor(x.shape)
        for outputs in ([x, y], [y, y]):
            with self.assertRaises(ValueError):
                b.prepare_decode([x, x], ids=(1, 2), out=outputs)
        y.addr = b.pointers[4]
        with self.assertRaises(ValueError):
            b.prepare_decode([x, x], ids=(1, 2), out=[Tensor(x.shape), y])
        b.buffers[4].addr += 16
        with self.assertRaises(ValueError):
            b.prepare_decode([x, x], ids=(1, 2))
        self.assertEqual(self.plans, 0)


class U8SLayout(unittest.TestCase):
    def test_vector_tags_only(self):
        codec = object.__new__(U8S)
        root = np.empty((32, 64), dtype=np.uint16)
        data = np.arange(32 + root.size // 4 + 46, dtype=np.uint32).view(np.uint8)
        saved = data.copy()
        codec.vector = False
        codec.layout(root, data)
        np.testing.assert_array_equal(saved, data)
        codec.vector = True
        codec.layout(root, data)
        start, end = 128, 128 + root.size
        np.testing.assert_array_equal(data[:start], saved[:start])
        np.testing.assert_array_equal(data[end:], saved[end:])
        before = saved[start:end].view(np.uint32).reshape(-1, 2, 32, 2)
        after = data[start:end].view(np.uint32).reshape(-1, 32, 2, 2)
        np.testing.assert_array_equal(after.transpose(0, 2, 1, 3), before)


if __name__ == "__main__":
    unittest.main()
