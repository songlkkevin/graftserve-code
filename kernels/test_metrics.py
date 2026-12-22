import random
import unittest


class BenchTests(unittest.TestCase):
    def setUp(self):
        import metrics
        self.api=metrics

    def test_dispatch_constraints(self):
        self.assertEqual(self.api.unrolls('u8p',[1,2,3,4],[1]*4,4096,8,[1,2,4]),[1,2,4])
        self.assertEqual(self.api.unrolls('u8',[1],[8],512,16,[1,2,4]),[1,2])
        for name,ids,rows in (('u8p',[1,0],[2,2]),('ans',[1],[9]),('u8v',[1],[16])):
            self.assertEqual(self.api.unrolls(name,ids,rows,4096,4,[1,2,4]),[0])

    def test_cta_and_large_m_paths(self):
        self.assertEqual(self.api.unrolls('u8p',[1,2],[16,32],4096,8,[1,2,4]),[1,2])
        self.assertTrue(self.api.in_block('u8p',8,8,2))
        for x in (('ans',1,8,2),('u8p',1,1,2),('u8p',9,8,2),('u8p',1,8,0)):
            self.assertFalse(self.api.in_block(*x))

    def test_shared_reduction_charges_padded_activation_rows(self):
        self.assertEqual(self.api.x_height(1),8)
        self.assertEqual(self.api.x_height(17),32)
        self.assertTrue(self.api.in_block('u8s',32,4,1,4,True))
        self.assertFalse(self.api.in_block('u8s',32,16,1,4,True))
        self.assertTrue(self.api.in_block('u8p',16,8,1,4,True))
        self.assertFalse(self.api.in_block('u8p',16,8,1,4,False))
        self.assertFalse(self.api.in_block('u8p',16,8,4,4,True))

    def test_active_root_and_large_groups_require_one_cooperative_block(self):
        def plans(ids,g,m=1,s=4):
            return self.api.plans('u8s',ids,[m]*len(ids),4096,s,g,[1,2],True,True,0)
        self.assertEqual(plans([0,1],2),[(1,True),(2,True)])
        self.assertEqual(plans([1,0],2),[(0,False)])
        self.assertEqual(plans([1,2,3,4]*2,8,8,16),[])
        self.assertEqual(plans([1,2,3,4]*2,8,1),[(1,True),(2,True)])
        self.assertEqual(plans([0,1,2,3,4],5,2),[(1,True),(2,True)])
        self.assertEqual(plans([1,2,3,4,2],5,2),[])
        self.assertEqual(plans([1,2,3,4]*2,8,32),[])
        self.assertEqual(plans([0,1],1),[(0,False)])

    def test_split_major_order_and_coalesced_large_m(self):
        self.assertEqual(self.api.plans('u8s',[1,2,3,4],[32]*4,4096,8,4,[1,2],False,True,0),
                         [(1,False),(2,False)])
        self.assertEqual(self.api.plans('u8s',[1,2,3,4],[32]*4,4096,8,4,[1,2],False,False,0),
                         [(0,False)])
        self.assertEqual(self.api.plans('u8s',[1,2],[2,4],4096,8,2,[4],False,True,0),
                         [(0,False)])

    def test_grouping_does_not_inflate_traffic(self):
        # A root and two deltas, one root request. 3 x [16, 256] BF16 weights.
        self.assertEqual(self.api.budget(16,256,[1,2,1],8192,[0,1024,2048]), (26752,13440))

    def test_deep_pipeline_requires_matching_kernel_and_shape(self):
        def candidates(m,g=1,method='u8s',split=4,block=True,pack=True,root=0):
            return self.api.plans(method,[1,2,3,4],[m]*4,4096,split,g,[2,4,8],block,pack,root)
        self.assertEqual(candidates(1),[(2,True),(4,True),(8,True)])
        self.assertEqual(candidates(4),[(2,True),(4,True),(8,True)])
        self.assertEqual(candidates(8,2),[(2,True),(4,True)])
        self.assertEqual(candidates(8,4),[(2,True)])
        self.assertEqual(candidates(8,method='u8p'),[(2,True)])
        self.assertEqual(candidates(8,root=32),[(2,True)])
        self.assertEqual(candidates(8,block=False),[(2,False)])
        self.assertEqual(candidates(1,block=False),[(2,False),(4,False)])
        self.assertEqual(candidates(32),[(2,True)])
        self.assertEqual(candidates(4,pack=False),[(2,True),(4,True)])

    def test_standalone_control_uses_the_optimized_single_model_plan(self):
        plan=self.api.control_plan
        self.assertEqual(plan('u8s',[1,2],[1,1],4096,0),(4,4,True,False))
        self.assertEqual(plan('u8s',[1,2],[4,1],4096,0),(4,4,True,True))
        self.assertEqual(plan('u8s',[0,1],[1,1],4096,0),(4,2,True,False))
        self.assertEqual(plan('ans1',[1,2],[1,1],4096,0),(4,1,False,False))
        self.assertEqual(plan('ans1',[1,2],[1,1],4096,16),(4,0,False,False))
        self.assertEqual(plan('u8s',[1,2],[1,1],4096,32),(4,2,True,False))

    def test_percentile_and_reference_relative_efficiency(self):
        s=self.api.summary([30,40,50], [19,18,20], 600, 240)
        self.assertEqual(s['p50_us'],19)
        self.assertEqual(s['goal_us'],16)
        self.assertAlmostEqual(s['eta'],16/19)
        self.assertAlmostEqual(s['speedup'],40/19)
        self.assertAlmostEqual(s['tbps'],240/19/1e6)

    def test_k8_repeats_are_explicit(self):
        self.assertEqual(self.api.case("1234:1,2,4,1"),([1,2,3,4],[1,2,4,1]))
        self.assertEqual(self.api.case("01:8"),([0,1],[8,8]))
        for bad in ('123:1,2','123:0','5:1','1:33','123412341:1'):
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

    def test_independent_twelve_bit_path_never_charges_a_shared_root(self):
        self.assertEqual(self.api.resident('direct12',500,[312,315]),627)
        self.assertEqual(self.api.resident('u8s',500,[312,315]),1127)
        def plans(m,g=1,ids=(0,2)):
            return self.api.plans('direct12',ids,[m]*len(ids),4096,4,g,[1,2,4,8],True,True,0)
        self.assertEqual(plans(1),[(1,True),(2,True),(4,True)])
        self.assertEqual(plans(8),plans(1))
        self.assertEqual(plans(8,2),[])
        self.assertEqual(plans(32),[(1,True),(2,True)])

    def test_wide_stripes_require_a_compatible_kernel_and_48k_shared_memory(self):
        def variants(m,s=4,n=32,g=1,method='u8s',ids=(1,2)):
            return self.api.plans(method,ids,[m]*len(ids),4096,s,g,[1,2,4],True,True,0,n)
        self.assertEqual(variants(32),[(1,True),(2,True)])
        self.assertEqual(variants(32,8,64),[])
        self.assertEqual(variants(8,4,32,2),[])
        self.assertEqual(variants(1,4,method='ans1'),[])
        self.assertEqual(variants(1,4,ids=(0,1)),[])
        self.assertEqual(variants(1,4,method='direct12',ids=(0,1)),[(1,True),(2,True)])

    def test_register_ans_block_dispatch(self):
        def variants(m,g=1):
            return self.api.plans('ans8r',[1,2,3,4],[m]*4,4096,8,g,[1,2,4],True,True,0)
        self.assertEqual(variants(1),[(1,True),(2,True),(4,True)])
        self.assertEqual(variants(8,2),[(1,True),(2,True)])
        self.assertEqual(variants(16),[(0,False)])

    def test_anchor_charges_only_required_prefix(self):
        cost=self.api.resident
        self.assertEqual(cost('a8',1664,[1400,1300],1024),3724)
        self.assertEqual(cost('a8',1664,[1400,0,1300],1024),4364)
        with self.assertRaises(ValueError):
            cost('a8',1664,[1400])
        for m in [1,8]:
            self.assertEqual(self.api.plans('a8',[1,2],[m,m],4096,4,1,[2,4],True,True,0),
                             [(2,True),(4,True)])
        self.assertEqual(self.api.plans('a8',[0,1],[1,1],4096,4,1,[4],True,True,0),[(0,False)])

    def test_prefetch_uses_only_enabled_specializations(self):
        def selected(method='a8',m=1,s=4,g=1,ids=(1,2),packed=True):
            return self.api.plans(method,ids,[m]*2,4096,s,g,[0,1,2,4,8],True,packed,0,16,True)
        for method in ('direct12','a8','u8s'):
            self.assertEqual(selected(method),[(2,True),(4,True),(8,True)])
            self.assertEqual(selected(method,8,1),selected(method))
            self.assertEqual(selected(method,32),[(2,True),(4,True)])
        self.assertEqual(selected('u8s',8,4,2),[])
        self.assertEqual(selected('a8',8,2),[])
        self.assertEqual(selected('a8',8,4,1,(0,1)),[])
        self.assertEqual(selected('a8',8,packed=False),[])
        self.assertEqual(selected('direct12',8,4,1,(0,1)),selected())
        self.assertEqual(selected('ans'),[])

    def test_prefetch_shared_activation_tile_has_no_global_split(self):
        def select(tile=32,s=1,m=32,model='direct12',g=1):
            return self.api.plans(model,[1,2],[m]*2,4096,s,g,[1,2,4,8],True,True,0,tile,True)
        self.assertEqual(select(),[(1,True),(2,True),(4,True)])
        self.assertEqual(select(64,model='u8s'),[(1,True),(2,True)])
        self.assertEqual(select(64,m=8),[(1,True),(2,True)])
        self.assertEqual(select(32,4),[])
        self.assertEqual(select(32,g=2),[])
        self.assertEqual(select(32,m=1),[])
        self.assertEqual(select(32,model='ans'),[])

    def test_hopper_uses_original_x_no_bf16_relayout(self):
        def variants(method='u8s',d=4096,s=1,prefetch=False,pack=False,n=64):
            return self.api.plans(method,[1,2],[2,32],d,s,1,[1,2,4,8],True,pack,0,n,prefetch,True)
        self.assertEqual(variants(),[(4,True),(8,True)])
        self.assertEqual(variants('direct12',d=192),[(4,True)])
        self.assertEqual(variants('a8'),variants())
        self.assertEqual(variants('ans8r'),[])
        self.assertEqual(variants(s=4),[])
        self.assertEqual(variants(prefetch=True),[])
        self.assertEqual(variants(pack=True),[])
        self.assertEqual(variants(n=16),[])


if __name__ == '__main__':
    unittest.main()
