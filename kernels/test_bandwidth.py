"""Planning for the H20 Direct12 + U8S specializations, without a CUDA runtime."""
import unittest
from bandwidth import bandwidth_plan


class BandwidthTest(unittest.TestCase):
    def test_per_variant_owns_a_full_projection(self):
        for n in (24576,28672):
            for k in range(1,5):
                for rows in ([1]*k,[1,3,7,8][-k:]):
                    plan=bandwidth_plan([1]*k,rows,n,4096,'individual')
                    self.assertEqual((plan.group,plan.parts,plan.unroll),(1,8,4))
                    self.assertEqual(plan.height,1 if max(rows)==1 else 8)
                    self.assertEqual(plan.workspace(k,4096),0 if max(rows)==1 else k*8*4096*2)
                    self.assertTrue(plan.individual)

    def test_active_count_and_packing(self):
        for k in range(1,5):
            for m in range(1,9):
                rows=[1]*(k-1)+[m]
                cfg=bandwidth_plan([1]*k,rows,24576,4096)
                self.assertEqual((cfg.group,cfg.parts,cfg.unroll),
                                 [(1,8,4),(2,8,4),(3,8,2),(4,4,2)][k-1])
                self.assertEqual(cfg.workspace(k,4096),
                                 k*4096*(16 if m>1 else 2 if k==4 else 0))
                self.assertEqual(cfg.individual,k==1)

    def test_active_base_at_any_position(self):
        for i in range(5):
            ids=[1]*5
            ids[i]=0
            for m in (1,2,8):
                p=bandwidth_plan(ids,[m]*5,28672,4096)
                self.assertEqual((p.group,p.parts,p.unroll),(5,4,2))
                self.assertEqual(p.workspace(5,4096),5*4096*(2 if m==1 else 16))
            self.assertIsNone(bandwidth_plan(ids,[1]*5,28672,4096,'individual'))

    def test_keep_existing_fallbacks(self):
        for flags,rows,n,d in [([1]*4,[9]*4,24576,4096),([1]*4,[2]*4,32,48),
                               ([0],[1],24576,4096),([1]*5,[1]*5,24576,4096),
                               ([0,1,1,1],[1]*4,24576,4096),([0,1,1,0,1],[1]*5,24576,4096)]:
            self.assertIsNone(bandwidth_plan(flags,rows,n,d))
        self.assertIsNone(bandwidth_plan([1],[1],24576,4096,'generic'))
        for ids,rows in [([1],[]),([] ,[]),([1],[0]),([1],[33]),([2],[1])]:
            with self.assertRaises(ValueError):
                bandwidth_plan(ids,rows,24576,4096)
        with self.assertRaises(ValueError):
            bandwidth_plan([1],[1],24576,4096,'other')

    def test_no_stale_or_unaligned_activations(self):
        for d in (48,144,4095,4097,16384):
            self.assertIsNone(bandwidth_plan([1]*4,[1]*4,24576,d))
        self.assertIsNone(bandwidth_plan([1],[8],24577,4096))
        self.assertIsNone(bandwidth_plan([1],[8],1<<20,4096))
