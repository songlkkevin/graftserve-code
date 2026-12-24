import random
import unittest


class BenchTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import metrics
        self.api=metrics

    def test_grouping_does_not_inflate_traffic(self):
        # A root and two deltas, one root request. 3 x [16, 256] BF16 weights.
        self.assertEqual(self.api.budget(16,256,[1,2,1],8192,[0,1024,2048]), (26752,13440))

    def test_percentile_and_reference_relative_efficiency(self):
        s=self.api.summary([30,40,50], [19,18,20], 600, 240)
        self.assertEqual(s['p50_us'],19)
        self.assertEqual(s['goal_us'],16)
        self.assertAlmostEqual(s['eta'],16/19)
        self.assertAlmostEqual(s['speedup'],40/19)
        self.assertAlmostEqual(s['tbps'],240/19/1e6)

    def test_slot_and_row_counts(self):
        self.assertEqual(self.api.case("1234:1,2,4,1"),([1,2,3,4],[1,2,4,1]))
        self.assertEqual(self.api.case("01:8"),([0,1],[8,8]))
        for bad in ('123:1,2','123:0','5:1','1:33','123412341:1','11:1','00:1'):
            with self.assertRaises(ValueError):
                self.api.case(bad)

    def test_rotate_layers_for_every_replay(self):
        rng=random.Random(17)
        seen=set()
        for _ in range(10):
            order=self.api.replay_order(3,4,rng)
            self.assertEqual(sorted(order),list(range(12)))
            self.assertEqual([i//4 for i in order], [0,1,2]*4)
            seen.add(tuple(order))
        self.assertGreater(len(seen),5)
        self.assertEqual(sorted(self.api.replay_order(1,4,rng)),list(range(4)))
