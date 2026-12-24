"""CPU-only checks for the H20 joint buffer, slot mapping and CLI."""
import contextlib
import io
import unittest

from codec.layout import layout
from decode.full import plan
from benchmarks.suite import bench_options


class JointLayoutTest(unittest.TestCase):
    def test_additional_hardware_seeds_are_paired_within_each_projection(self):
        from benchmarks.joint_report import validate_seed_coverage
        def series(projection, *seeds):
            return [dict(projection=projection, seed=seed) for seed in seeds]
        baseline = series('gate_up', 6101, 6102, 6103)
        narrow = series('o', 6101)
        validate_seed_coverage('app_counters', [baseline, baseline[::-1], narrow])
        for mode, other in (('paired', narrow), ('app_counters', series('gate_up', 6101)),
                            ('app_counters', series('gate_up', 6101, 6102, 6104))):
            with self.assertRaises(ValueError):
                validate_seed_coverage(mode, [baseline, other])

    def test_physical_rate_uses_profiled_duration(self):
        from benchmarks.report_common import hardware_rates
        fused = dict(method='joint', dram_read=620000000, dram_write=4000000,
                     profile_ns=200000, p50_us=1.)
        dense = dict(method='cublas', dram_read=790000000, dram_write=10000000,
                     profile_ns=250000, p50_us=2.)
        hardware_rates([fused, dense])
        self.assertAlmostEqual(fused['dram_tbps'], 3.12)
        self.assertAlmostEqual(fused['dram_ratio'], .975)
        self.assertAlmostEqual(dense['dram_ratio'], 1.)

    def test_device_buffers_must_not_overlap_outputs(self):
        from common.abi import check_outputs
        # Separate adjacent views of a contiguous allocation are valid.
        sources = [(0, 4096), (4096, 4224), (4096, 4224)]
        check_outputs(sources, [(4224, 8000), (8000, 9000)])
        for ranges in ([(200, 300)], [(4200, 4300)], [(8000, 8100), (8000, 8100)],
                       [(4224, 8000), (7996, 9000)], [(8000, 9000), (7900, 10000)]):
            with self.assertRaises(ValueError):
                check_outputs(sources, ranges)

    def test_no_padding_or_duplicate_streams(self):
        for n in (16, 112, 4096, 6144, 24576, 28672):
            z = n*4096
            for lengths in ((0, 0, 0, 0, 0), (16, 8, 16, 0, 40),
                            (2*z, 2*z, 2*z, 2*z, 2*z)):
                root = z*3//2+lengths[0]
                deltas = [z+x for x in lengths[1:]]
                regions = layout(n, 4096, root, deltas)
                end = (n//16)*(4096//32)*2816
                for i, (start, offset, size) in enumerate(regions):
                    self.assertEqual(offset, end)
                    self.assertEqual(size, lengths[i])
                    self.assertEqual(start, z if i else z*3//2)
                    # Translate the first and last raw pointers from each
                    # canonical stream exactly as the GPU packer does.
                    unit = 8 if i else 16
                    for lane in (0, 1, 31):
                        for byte in range(0, size, max(unit, size-unit)):
                            tag = (start+byte)//unit
                            tag += (offset-start)//unit - 16*lane//unit
                            self.assertTrue(0 <= tag < 1 << 28)
                            self.assertEqual(16*lane + unit*tag, offset+byte)
                    end += size
                self.assertEqual(end, root+sum(deltas))

    def test_bounds_before_device_launch(self):
        z = 16*4096
        root = z*3//2
        for n, d, r, streams in (
                (0, 4096, root, [z]*4), (15, 4096, root, [z]*4),
                (16, 2048, root, [z]*4), (16, 4096, root, [z]*3),
                (16, 4096, root-16, [z]*4), (16, 4096, root+8, [z]*4),
                (16, 4096, root, [z]*3+[z-8]), (16, 4096, root, [z]*3+[z+1]),
                (16, 4096, root, [z]*3+[(1 << 31)-root-3*z])):
            with self.assertRaises(ValueError):
                layout(n, d, r, streams)
        with self.assertRaises(ValueError):
            layout(16, 4096, root + 2*z + 16, [z]*4)
        with self.assertRaises(ValueError):
            layout(16, 4096, root, [z, z, z, 3*z+8])

    def test_order_and_compact_activation_height(self):
        for n in (4096, 6144, 24576, 28672):
            for ids in ([4, 1, 3, 2], [4, 1, 0, 3, 2]):
                for m in range(1, 9):
                    h, parts, order = plan(n, ids, [m]+[1]*(len(ids)-1))
                    self.assertEqual(h, (1, 2, 4, 4, 8, 8, 8, 8)[m-1])
                    expected = {4096: 6 if len(ids) == 4 else 5, 6144: 4}
                    self.assertEqual(parts, expected.get(n, 1))
                    self.assertEqual([ids[i] for i in order], sorted(ids))

    def test_short_five_model_o_and_down(self):
        from decode.full import tiling
        for d in (4096, 12288, 14336):
            for k in (4, 5):
                for m in range(1, 9):
                    ids = list(range(5-k, 5))
                    h, parts, _ = plan(4096, ids, [1]*(k-1)+[m], d)
                    short = k == 5 and m <= 4
                    expected = 6 if k == 4 else (4 if short and d == 14336 else 5)
                    tile = 64 if short and d == 4096 else 16
                    self.assertEqual((parts, tiling(4096, k, d, h)), (expected, (expected, tile)))
                    self.assertEqual(4096 % tile, 0)
                    step = (d//32+parts-1)//parts
                    self.assertLess(step*(parts-1), d//32)
                    if tile == 64:
                        self.assertLessEqual(k*h*(d*2+16), 227328)
                        self.assertLessEqual(32*(tile//16)*parts*96, 65536)

    def test_short_reduction_keeps_the_swizzle_within_each_model(self):
        for h in (2, 4, 8):
            positions = []
            for g in range(5):
                for token in range(h):
                    for col in range(16):
                        i = token*16+col
                        src = g*16*h+(i^((i >> 2) & 24))
                        self.assertEqual(src//(16*h), g)
                        positions.append(src)
            self.assertEqual(sorted(positions), list(range(5*16*h)))

    def test_warps_fit_the_h20_register_file_and_cover_every_stripe(self):
        from decode.full import tiling
        for n in (16, 112, 1584, 4096, 6144, 24576, 28672):
            for k in (4, 5):
                parts, width = tiling(n, k)
                stripes = width // 16
                regs = 80 if parts == 6 or n == 28672 else 96
                warps = stripes * parts
                if n == 6144:
                    self.assertEqual((parts, width), (4, 16))
                if n == 4096:
                    self.assertEqual((parts, width), (6 if k == 4 else 5, 16))
                if n in (4096, 6144):
                    self.assertLessEqual(78, n // width)
                    self.assertLessEqual(n // width, 78 * (65536 // (32 * warps * regs)))
                self.assertLessEqual(32 * warps, 1024)
                self.assertLessEqual(32 * warps * regs, 65536)
                self.assertTrue(stripes == 1 or parts == 1)
                hits = [0] * (n//16)
                for block in range((n + width-1)//width):
                    for w in range(warps):
                        stripe = block*stripes + (w if parts == 1 else 0)
                        if stripe < len(hits):
                            hits[stripe] += 1
                self.assertEqual(hits, [parts] * (n//16))

    def test_all_reduction_intervals_are_nonempty_and_cover_d_exactly(self):
        from decode.full import tiling
        for n, d in ((4096, 12288), (4096, 14336), (4096, 4096), (6144, 4096)):
            z = n*d
            deltas = [z+8*i for i in range(4)]
            root = z*3//2+16
            last = layout(n, d, root, deltas)[-1]
            self.assertEqual(last[1]+last[2], root+sum(deltas))
            for k in (4, 5):
                parts, _ = tiling(n, k)
                count = d//32
                step = (count+parts-1)//parts
                lengths = [min(step, count-w*step) for w in range(parts)]
                self.assertGreater(min(lengths), 0)
                self.assertEqual(sum(lengths), count)
                self.assertEqual(lengths[-1], count-(parts-1)*step)
                self.assertEqual((-d) % (32*parts), (step-lengths[-1])*32)
        for n, d in ((16, 12288), (6144, 14336), (4096, 8192)):
            with self.assertRaises(ValueError):
                layout(n, d, n*d*3//2, [n*d]*4)

    def test_joint_default_serves_the_base_and_all_four_variants(self):
        from benchmarks.metrics import case
        args = ['--joint', '--root', 'r12', '--methods', 'u8s']
        for family in ('qwen3', 'llama'):
            opts = bench_options(args + ['--family', family])
            self.assertEqual(opts.cases, ['01234:1'])
            self.assertEqual(case(opts.cases[0]), ([0, 1, 2, 3, 4], [1]*5))
        self.assertEqual(bench_options([]).cases, ['01234:1'])
        selections = ['01234:8,1,1,1,1', '1234:1']
        self.assertEqual(bench_options(args + ['--cases', *selections]).cases, selections)

    def test_controls_and_invalid_requests(self):
        args = ['--joint', '--root', 'r12', '--methods', 'u8s']
        a = bench_options(args+['--controls', '--rotate', '--cases', '1234:1', '43021:1,2,1,3,8'])
        self.assertTrue(a.joint and a.controls and a.rotate)
        self.assertTrue(bench_options([]).joint)
        for family in ('qwen3', 'llama'):
            for projection in ('gate_up', 'qkv', 'o', 'down'):
                b = bench_options(args+['--family', family, '--projection', projection])
                self.assertEqual(b.projection, projection)
        for invalid in (['--cases', '123:1'], ['--cases', '1233:1'],
                        ['--cases', '0123:1'], ['--cases', '1234:9'],
                        ['--standalone'], ['--matched'],
                        ['--wg'], ['--root', 'bf16'], ['--methods', 'u7'],
                        ['--cases', '1234:1', '1234:1'], ['--layer', '999']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                bench_options(args+invalid)

    def test_permutations_and_mixed_lengths(self):
        from itertools import permutations
        for count in (4, 5):
            for ids in permutations(range(5-count, 5)):
                rows = [(slot + 1) for slot in ids]
                h, _, order = plan(24576, ids, rows)
                self.assertEqual(h, 8)
                self.assertEqual([rows[i] for i in order], list(range(6-count, 6)))

    def test_report_recomputes_bandwidth_and_rejects_unpaired_data(self):
        from benchmarks.joint_report import validate_group, summarize
        from benchmarks.metrics import budget, summary
        spec = dict(family='qwen3', layer=18, projection='gate_up', case='1234:1',
                    n=24576, d=4096, synthetic=False, seed=42, max_rel_l2=.001,
                    max_abs=.03, scratch=0, split=1, g=1, kind='native', tile_n=16)
        q_ref, q = budget(24576, 4096, [1]*4, 594000000, [])
        ref, times = [256., 260., 251.], [190., 194., 191.]
        dense = dict(spec, method='cublas', q=q_ref, q_ref=q_ref, us=ref,
                     resident=24576*4096*8, **summary(ref, ref, q_ref, q_ref))
        new = dict(spec, method='joint', q=q, q_ref=q_ref, us=times, g=4,
                   split=1, tile_n=320, kind='fused', scratch=0, resident=594000000,
                   **summary(ref, times, q_ref, q))
        meta = dict(joint=dict(exact_weights=5, resident=594000000),
                    u8s=dict(root=154000000, streams=[110000000]*4))
        validate_group([new, dense], meta, 42, 3, False)
        controls = dict(meta, direct12=dict(root=154000000, streams=[155000000]*4))
        _, active = budget(24576, 4096, [1]*4, 620000000, [])
        direct = dict(new, method='direct12', q=active, resident=620000000, g=1, split=4, tile_n=16,
                      **summary(ref, times, q_ref, active))
        validate_group([new, dense, direct], controls, 42, 3, True)
        with self.assertRaises(ValueError):
            validate_group([new, dense], controls, 42, 3, True)
        row = summarize('paired', [new])
        self.assertEqual(row['meets_95'], 1)
        self.assertAlmostEqual(row['eta'], (q/191.)/(q_ref/256.))
        self.assertEqual(row['p95_us'], new['p95_us'])
        for bad in (dict(new, seed=44), dict(new, q=q+1), dict(new, eta=1.01),
                    dict(new, family='llama'), dict(new, case='1234:2'), dict(new, layer=35),
                    dict(new, tile_n=16), dict(new, split=3), dict(new, scratch=32768), dict(new, us=[190.])):
            with self.assertRaises(ValueError):
                validate_group([bad, dense], meta, 42, 3, False)
        for group in ([new], [dense], [new, new, dense]):
            with self.assertRaises(ValueError):
                validate_group(group, meta, 42, 3, False)
        with self.assertRaises(ValueError):
            summarize('paired', [new, new])
        # A two-run median over the threshold must not hide a failed seed.
        alternate = dict(new, seed=43, eta=.94)
        scores = summarize('paired', [new, alternate])
        self.assertGreater(scores['eta'], .95)
        self.assertEqual((scores['eta_min'], scores['meets_95']), (.94, 1))

    def test_expected_graph_launches_in_hardware_report(self):
        from benchmarks.joint_report import validate_group
        from benchmarks.metrics import budget
        qref, q = budget(24576, 4096, [1]*4, 594000000, [])
        info = dict(joint=dict(exact_weights=5, resident=594000000),
                    u8s=dict(root=154000000, streams=[110000000]*4))
        desc = dict(family='qwen3', layer=18, projection='gate_up', case='1234:1',
                    n=24576, d=4096, synthetic=False, seed=88, max_rel_l2=.001,
                    max_abs=.03, q_ref=qref, us=[])
        dense = dict(desc, method='cublas', q=qref, resident=24576*4096*8,
                     kind='native', g=1, split=1, kernels=4, scratch=0, tile_n=16)
        fused = dict(desc, method='joint', q=q, resident=594000000, kind='fused',
                     g=4, split=1, kernels=1, scratch=0, tile_n=320)
        validate_group([dense, fused], info, 88, 0, False)
        validate_group([dict(dense, kernels=8, reductions=4), fused], info, 88, 0, False)
        for bad in ([dict(dense, kernels=1), fused], [dense, dict(fused, kernels=2)],
                    [dict(dense, kernels=8), fused], [dict(dense, kernels=5, reductions=1), fused]):
            with self.assertRaises(ValueError):
                validate_group(bad, info, 88, 0, False)

    def test_o_short_input_has_five_partitions_but_no_input_kernel(self):
        from benchmarks.joint_report import validate_group
        from benchmarks.metrics import budget
        n, d = 4096, 4096
        size = 100000000
        qref, q = budget(n, d, [4]*5, size, [])
        info = dict(joint=dict(exact_weights=5, resident=size),
                    u8s=dict(root=28000000, streams=[18000000]*4))
        desc = dict(family='qwen3', layer=18, projection='o', case='01234:4',
                    n=n, d=d, synthetic=False, seed=78, max_rel_l2=.001,
                    max_abs=.03, q_ref=qref, us=[], scratch=0)
        dense = dict(desc, method='cublas', q=qref, resident=n*d*10,
                     kind='native', g=1, split=1, kernels=5, tile_n=16)
        fused = dict(desc, method='joint', q=q, resident=size, kind='fused',
                     g=5, split=5, kernels=1, tile_n=64)
        validate_group([dense, fused], info, 78, 0, False)
        for fields in (dict(kernels=2), dict(scratch=5*4*d*2), dict(tile_n=16)):
            with self.assertRaises(ValueError):
                validate_group([dense, dict(fused, **fields)], info, 78, 0, False)
