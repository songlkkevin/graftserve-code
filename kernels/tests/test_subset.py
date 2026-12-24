"""Descriptor and request invariants, independent of the CUDA runtime."""
import itertools
import unittest

from decode.selective import selection


class SubsetTest(unittest.TestCase):
    def test_all_orders(self):
        checked = 0
        for k in range(1, 6):
            for slots in itertools.combinations(range(1, 5), k-1):
                for ids in itertools.permutations((0, *slots)):
                    for m in range(1, 9):
                        h, order = selection(ids, [1]*(k-1)+[m])
                        self.assertEqual([ids[i] for i in order], [0, *slots])
                        self.assertEqual(h, (1, 2, 4, 4, 8, 8, 8, 8)[m-1])
                    checked += 1
        self.assertEqual(checked, 1+8+36+96+120)

    def test_invalid_slots_and_rows(self):
        for ids, rows in [([], []), ([1], [1]), ([0], [0]), ([0], [9]), ([0], [1, 2]),
                          ([1, 2], [1, 1]), ([0, 1, 1], [1]*3),
                          ([0, 0], [1, 8]), ([0, -1], [1, 2]), ([5, 0], [4, 4]),
                          ([0, 1], [0, 8]), ([0, 2], [3, 9]), ([3, 0], [4]),
                          ([0, 1.0], [3, 2]), ([0, True], [1, 1]), ([0, 1], [1.5, 8])]:
            with self.subTest(ids=ids, rows=rows), self.assertRaises(ValueError):
                selection(ids, rows)


class SubsetReportTest(unittest.TestCase):
    def test_base_only_grid(self):
        from benchmarks.subset_suite import cases, options
        self.assertEqual(list(cases([1], ['1', '2', '4', '8', 'base', 'variants'])),
                         ['0:1', '0:2', '0:4', '0:8'])
        opt = options(['--k', '1', '2', '--out', 'unused.jsonl'])
        self.assertEqual(len(opt.cases), 4 + 6*4)
        self.assertEqual(opt.cases[:4], ['0:1', '0:2', '0:4', '0:8'])

    def test_grid(self):
        from benchmarks.metrics import case
        from benchmarks.subset_suite import cases
        for k, count in [(2, 4), (3, 6), (4, 4), (5, 1)]:
            grid = list(cases([k], ['1', '2', '4', '8', 'base', 'variants']))
            self.assertEqual(len(set(grid)), 6*count)
            for request in grid:
                ids, rows = case(request)
                self.assertEqual(len(ids), k)
                self.assertEqual(ids[0], 0)
                self.assertEqual(ids, sorted(set(ids)))
                selection(ids, rows)
            self.assertEqual(case(grid[-2])[1], [8]+[1]*(k-1))
            self.assertEqual(case(grid[-1])[1], [1]+[8]*(k-1))

    def test_only_count_selected_streams(self):
        from benchmarks.subset_report import validate_panel
        z = 4096*4096
        root, deltas = 3*z//2, [z+8*i for i in range(1, 5)]
        info = dict(family='qwen3', layer=18, u8s=dict(root=root, streams=deltas))
        rows, ids = [1, 8, 2], [2, 0, 4]
        io = 2*sum(rows)*8192
        p = dict(n=4096, d=4096, projection='o', route='subset', q_ref=6*z+io, q=root+deltas[1]+deltas[3]+io,
                 resident=root+sum(deltas), max_rel_l2=.002, max_abs=.01, parts=4, tile=16, scratch=0)
        validate_panel(p, 'subset', info, ids, rows)
        for change in (dict(q=p['q']+root), dict(q=p['q']+deltas[0]),
                       dict(route='v8'), dict(route='cublas'), dict(resident=p['q']-io),
                       dict(scratch=20), dict(max_abs=float('nan'))):
            with self.assertRaises(ValueError):
                validate_panel({**p, **change}, 'subset', info, ids, rows)
        io = 2*8*8192
        base = dict(p, q_ref=2*z+io, q=root+io)
        validate_panel(base, 'subset', info, [0], [8])
        with self.assertRaises(ValueError):
            validate_panel(dict(base, q=root+deltas[0]+io), 'subset', info, [0], [8])

    def test_recompute_event_metrics(self):
        from benchmarks.metrics import summary
        from benchmarks.report_common import validate_times
        ref, events = [100, 101, 90], [73, 79, 72]
        record = dict(us=events, q=300, q_ref=400, **summary(ref, events, 400, 300))
        validate_times(record, ref, 3)
        for key in ('p95_us', 'ref_us', 'speedup', 'eta', 'q'):
            with self.assertRaises(ValueError):
                validate_times({**record, key:record[key]+1}, ref, 3)
        with self.assertRaises(ValueError):
            validate_times(record, ref, 4)

    def test_package_source_fingerprints(self):
        from benchmarks.report_common import checked_files, source_hashes
        files = source_hashes()
        files.update({name+'.so': '1'*64 for name in ('pack', 'decode', 'joint', 'subset')})
        checked_files(files, subset=True)
        for source in ('decode/selective.cu', 'codec/direct12.cuh', 'baselines/direct12.cu'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                checked_files({k: v for k, v in files.items() if k != source}, subset=True)

    def test_legacy_fingerprint_includes_sources_and_runtime(self):
        from benchmarks.subset_report import fingerprints
        paths = ('subset.so joint.so pack.so decode.so subset.cu joint.cu decode.cu '
                 'joint_codec.cuh stripe.cuh pack.cpp byte.hpp root12.hpp packing.py '
                 'subset.py subset_bench.py subset_suite.py joint.py bench.py engine.py '
                 'suite.py metrics.py layers.py counters.py').split()
        meta = dict(gpu='H20', sm=78, cuda='12.8', torch='2', cublas=12, nvcc='12.8',
                    files={k:'1'*64 for k in paths})
        key = fingerprints(meta)
        self.assertNotEqual(key, fingerprints(dict(meta, sm=80)))
        meta['files']['subset.cu'] = '2'*64
        self.assertNotEqual(key, fingerprints(meta))
        del meta['files']['joint.so']
        with self.assertRaises(ValueError):
            fingerprints(meta)
