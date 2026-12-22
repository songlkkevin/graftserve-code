import unittest

import numpy as np


class RateTests(unittest.TestCase):
    def test_all_layers_use_the_same_matrix_order_and_counts_as_h20(self):
        from linear import matrix_from_model, projection_sizes
        for family,layers,mid in [('qwen3',36,12288),('llama',32,14336)]:
            sizes=projection_sizes(family)
            self.assertEqual(len(sizes),4*layers)
            self.assertEqual(sizes[layers-1,'gate_up'],2*mid*4096)
            self.assertEqual(sizes[0,'down'],mid*4096)
            self.assertEqual(sizes[0,'qkv'],6144*4096)
            self.assertEqual(sizes[0,'o'],4096**2)
        tensors={f'model.layers.1.{part}.{name}_proj.weight':np.full((2,3),i,dtype='<u2')
                 for i,(part,name) in enumerate([('mlp','up'),('self_attn','v'),('mlp','gate'),
                                                  ('self_attn','q'),('self_attn','k')])}
        for group,order in [('gate_up',[2,0]),('qkv',[3,4,1])]:
            m=matrix_from_model(tensors,1,group)
            self.assertTrue(m.flags.c_contiguous)
            self.assertEqual(m[:,0].tolist(),np.repeat(order,2).tolist())
        with self.assertRaises(KeyError):
            matrix_from_model(tensors,0,'qkv')

    def test_independent_root_and_delta_roundtrip_use_the_right_tensor(self):
        from rates import roundtrip
        root=np.full((16,16),5,dtype='<u2')
        target=root+10
        calls=[]

        class Codec:
            def pack(self,method,a,b):
                calls.append((method,a,b))
                return np.ones(311,dtype=np.uint8)

            def unpack(self,method,a,raw):
                return a if method in ('anchor','r12') else target

        for method,expected in [('anchor',root),('r12',root),('direct12',target),('a8',root)]:
            self.assertEqual(roundtrip(Codec(),method,root,target),311)
            name,a,b=calls[-1]
            self.assertIs(a,expected)
            self.assertIs(b,target if method=='a8' else None)
            self.assertEqual(name,'r12' if method=='direct12' else method)
        bad=Codec()
        bad.unpack=lambda *args: root
        with self.assertRaises(ValueError):
            roundtrip(bad,'direct12',root,target)
