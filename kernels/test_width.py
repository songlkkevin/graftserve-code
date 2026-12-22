"""Bit-exact widths, physical byte accounting and a lossless Direct12 base."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from packing import Packer


class WidthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        src = Path(__file__).resolve().parent
        lib = Path(tmp.name) / 'pack.so'
        subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-fPIC', '-shared', str(src/'pack.cpp'),
                        str(src.parent/'compression/codec.cpp'), '-o', str(lib)], check=True)
        cls.pk = Packer(lib)

    def test_width_payload_lengths_and_boundaries(self):
        from widths import Layout
        for width in range(4, 12):
            cfg = Layout(width)
            for count in (256, 4096, 4096+256, 32768):
                a = np.full((16, count//16), 0xbe20, dtype='<u2')
                b = a.copy()
                bias = 1 << (width-1)
                b[0, 0] -= bias
                b[0, 1] += bias-1
                b[0, 2] += bias
                b[0, 4] -= bias+1
                b[1, 0] ^= 32768
                # The all-zero biased tuple collides with the reserved pointer.
                b[2::8, :2] -= bias
                encoded = cfg.pack(self.pk, a, b)
                self.assertEqual(encoded.size, cfg.main_bytes(count) + 4*8)
                np.testing.assert_array_equal(cfg.unpack(self.pk, a, encoded), b)
                with self.assertRaises(ValueError):
                    cfg.unpack(self.pk, a, encoded[:-1])
                with self.assertRaises(ValueError):
                    cfg.unpack(self.pk, a, np.append(encoded, np.uint8(0)))
                raw = cfg.pack(self.pk, a, a^32768)
                self.assertEqual(raw.size, cfg.main_bytes(count) + count*2)
                np.testing.assert_array_equal(cfg.unpack(self.pk, a, raw), a^32768)
                broken = raw.copy()
                broken[0] ^= 1
                with self.assertRaises(ValueError):
                    cfg.unpack(self.pk, a, broken)

    def test_cross_layout_and_original_bytes(self):
        from widths import Layout
        rng = np.random.default_rng(941)
        a = rng.integers(0, 65536, size=(64, 272), dtype='<u2')
        common = (a & 0x83ff) | 0x3a00
        for bits in range(4, 12):
            cfg = Layout(bits)
            for x in (a,common):
                y = (x + rng.integers(-(1 << (bits-1)),1 << (bits-1),x.shape)).astype('<u2')
                y.flat[::41] ^= 0x8000
                encoded = cfg.pack(self.pk, x, y)
                root = self.pk.unpack('r12',x^65535,self.pk.pack('r12',x,None))
                np.testing.assert_array_equal(cfg.unpack(self.pk, root, encoded), y)
                if bits == 8:
                    old = self.pk.pack('u8s', x, y)
                    np.testing.assert_array_equal(old, encoded)

    def test_compact_escapes_and_invalid_specs(self):
        from widths import Layout
        for key in ((3,),(12,),(6,True)):
            with self.assertRaises(ValueError):
                Layout(*key)
        a = np.full((16,272), 0x3d80, dtype='<u2')
        cfg = Layout(8, True)
        b = a.copy()
        b[0,0] = 0xbb12
        b[1,0] = 0x7fff
        b[0,-1] = 0x3800
        data = cfg.pack(self.pk, a, b)
        self.assertEqual(data.size, cfg.main_bytes(a.size) + 4+8+4)
        np.testing.assert_array_equal(cfg.unpack(self.pk, a, data), b)
        for pattern in (a^32768, np.zeros_like(a), np.arange(a.size, dtype='<u2').reshape(a.shape)):
            data = cfg.pack(self.pk, a, pattern)
            np.testing.assert_array_equal(cfg.unpack(self.pk, a, data), pattern)
            with self.assertRaises(ValueError):
                cfg.unpack(self.pk, a, data[:-1])

    def test_one_format_per_projection(self):
        from unittest.mock import patch
        a=np.full((16,512),0x3c21,dtype='<u2')
        opposite=a^0x8000
        # No need to try the alternative when deltas fit in the minimum
        # possible Direct12 space. A root request adds no delta.
        with patch.object(self.pk,'pack',wraps=self.pk.pack) as pack:
            layout,streams=self.pk.choose_streams(a,[a,None,a+1])
            self.assertEqual(layout,'u8s')
            self.assertIsNone(streams[1])
            self.assertEqual([call.args[0] for call in pack.call_args_list],['u8s']*2)
        # A tie stays shared even if one delta is expensive.
        self.assertEqual(self.pk.choose_streams(a,[a,a,a,opposite])[0],'u8s')
        # For high exception rates compare actual bytes, not just the floor.
        costly=np.zeros_like(a)
        self.assertEqual(self.pk.choose_streams(a,[costly])[0],'u8s')
        layout,streams=self.pk.choose_streams(a,[None,opposite,a,opposite])
        self.assertEqual(layout,'direct12')
        self.assertIsNone(streams[0])
        for x,y in zip(streams[1:],[opposite,a,opposite]):
            np.testing.assert_array_equal(self.pk.unpack('r12',a,x),y)
        with self.assertRaises(ValueError):
            self.pk.choose_streams(a,[opposite[:,:256].copy()])


class KernelTest(unittest.TestCase):
    def test_launch_guard(self):
        from widths import supported
        def ok(**overrides):
            opts = dict(method='u8s', ids=[1,2,3,4], rows=[1]*4, d=4096, group=2,
                        parts=8, unroll=4)
            opts.update(overrides)
            return supported(**opts)
        self.assertTrue(ok())
        self.assertTrue(ok(rows=[1,2,4,1]))
        self.assertTrue(ok(ids=[0,1,2,3], group=1))
        self.assertFalse(ok(group=3))
        self.assertFalse(ok(group=4, unroll=8))
        self.assertFalse(ok(d=4000))
        self.assertFalse(ok(parts=32))
        self.assertFalse(ok(unroll=0))
        self.assertFalse(ok(method='ans'))
        self.assertFalse(ok(ids=[1,0,2,3], group=2))
        for method in ('u4s','u5s','u6s','u7s','u9s','u10s','u11s','u8sc'):
            self.assertTrue(ok(method=method, unroll=2, parts=4))
            self.assertTrue(ok(method=method, group=1, unroll=4, parts=4))
            self.assertFalse(ok(method=method, unroll=8, parts=4))

    def test_exact_base_prefetch_entry(self):
        from metrics import plans
        def choices(g=2, root=32, method='u8s', ids=(1,2,3,4), m=1):
            return plans(method, ids, [m]*len(ids), 4096, 8, g,
                         [0,1,2,4,8], True, True, root, 16, True)
        self.assertIn((4,True), choices())
        self.assertIn((2,True), choices(4, m=8))
        self.assertEqual(choices(root=16), [])
        self.assertEqual(choices(method='ans1'), [])
        self.assertEqual(choices(ids=(0,1)), [(2,True)])
        self.assertEqual(choices(g=3,ids=(1,2,3)), [(2,True)])
        self.assertEqual(choices(g=3,ids=(1,0,3)), [(2,True)])
        self.assertEqual(choices(g=4,ids=(0,1,2,3)), [(2,True)])
        self.assertEqual(choices(g=5,ids=(1,2,0,3,4)), [(2,True)])
        self.assertFalse(choices(g=3,ids=(0,2,0)))
        self.assertFalse(choices(g=5,ids=(1,2,3,4,1)))
        self.assertFalse(choices(g=3,ids=(1,2,3),method='u7s'))
        self.assertFalse(choices(g=5,ids=(0,1,2,3,4),m=16))


    def test_warp_reduction_and_packed_inputs(self):
        from widths import supported
        for m in (16,32):
            for g,u in [(1,4),(2,2)]:
                self.assertTrue(supported('u8s',[1,2],[m,2],4096,g,1,u))
                self.assertFalse(supported('u8s',[1,2],[m,2],4096,g,1,8))
                self.assertFalse(supported('u8s',[0,2],[m,2],4096,g,1,u))
                self.assertFalse(supported('u8s',[1,2],[8,1],4096,g,1,u))
                self.assertFalse(supported('u7s',[1,2],[m,2],4096,g,1,u))

    def test_hopper_direct12_u8s(self):
        from metrics import plans
        from suite import bench_options
        def wg(meth='u8s',root=32,ids=(1,2,3,4)):
            return plans(meth,ids,[32]*len(ids),4096,1,1,[2,4,8],True,False,root,64,False,True)
        self.assertEqual(wg(), [(4,True),(8,True)])
        self.assertFalse(wg(root=16))
        self.assertFalse(wg('u7s'))
        self.assertFalse(wg('direct12'))
        self.assertFalse(wg(ids=(0,2,3,4)))
        args = '--methods u8s --root r12 --wg --block --groups 1 --tile-n 64 --splits 1 --unrolls 4 8 --matched'.split()
        self.assertTrue(bench_options(args).matched)

    def test_same_batch_and_standalone_are_disjoint(self):
        from suite import bench_options
        from contextlib import redirect_stderr
        from io import StringIO
        args = '--root r12 --methods u7s u8s --prefetch --block --pack-x --groups 2 --splits 8 --unrolls 2'.split()
        self.assertTrue(bench_options(args+['--matched']).matched)
        self.assertTrue(bench_options(args+['--standalone']).standalone)
        for bad in (args+['--standalone','--matched'], args+['--controls'],
                    ['--methods','u6s'], args+['--standalone','--cases','1234:8'],
                    ['--root','r12','--methods','u7s','--prefetch','--matched']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench_options(bad)



class StudyTests(unittest.TestCase):
    def test_fixed_serving_plan_is_executable(self):
        from widths import decode_plan, supported
        for ids,rows,expected in (
            ([1,2,3,4],[1]*4,(4,4,2)), ([1,2,3,4],[1,2,4,1],(4,4,2)),
            ([1,2,3,4],[8]*4,(4,4,2)), ([1,2,0,3,4],[8,1,2,5,3],(5,4,2)),
            ([0,1,2,3,4],[1]*5,(5,4,2)), ([1,2,0],[8]*3,(3,4,2)),
            ([1],[1],(1,4,4)), ([1,2,3],[1]*3,(3,4,2)),
            ([1,2,3,4],[16]*4,(2,1,2)), ([1,2,3,4],[32]*4,(1,1,4)),
            ([0,1],[32]*2,(1,4,2))):
            self.assertEqual(decode_plan(ids,rows,24576,4096),expected)
            self.assertTrue(supported('u8s',ids,rows,4096,*expected))
        self.assertEqual(decode_plan([1,2,3,4],[16]*4,28672,4096),(1,1,4))
        for m in (1,8):
            for d in (4096,12288,14336):
                self.assertEqual(decode_plan([1,2,3,4],[m]*4,4096,d),(2,4,2))
                self.assertEqual(decode_plan([1,2,0,4],[m]*4,4096,d),(4,4,2))
            self.assertEqual(decode_plan([1,2,3,4],[m]*4,6144,4096),(4,4,2))
        self.assertIsNone(decode_plan([1],[1],16,16))

    def test_whole_study_only_runs_the_requested_explicit_root(self):
        from r12_suite import study, PROFILE
        from suite import bench_options
        from metrics import case, plans
        from widths import BY_NAME
        for family in ('qwen3','llama'):
            jobs=study(family)
            self.assertFalse(set(PROFILE)-jobs.keys())
            self.assertEqual(len([k for k in jobs if k.startswith('repeat')]),5)
            for name,argv in jobs.items():
                a=bench_options(argv)
                self.assertEqual(a.family,family)
                self.assertEqual(a.root,'r12')
                self.assertEqual(set(a.methods),set(BY_NAME) if name in ('widths','export') else {'u8s'})
                self.assertEqual(a.standalone,name=='export')
                self.assertEqual(a.matched,name!='export')
                if name.startswith('repeat'):
                    self.assertEqual((a.warmup,a.samples),(20,101))
                    self.assertIn('1234:1,2,4,1',a.cases)
                for selection in a.cases:
                    ids,rows=case(selection)
                    for method in a.methods:
                        self.assertTrue(any(plans(method,ids,rows,4096,s,g,a.unrolls,
                            a.block,a.pack_x,32,a.tile_n,a.prefetch,a.wg)
                            for s in a.splits for g in a.groups),(name,selection,method))


if __name__ == '__main__':
    unittest.main()
