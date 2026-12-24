"""CPU-only audit of measured traffic and the current control set."""
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.layers import MODELS
from benchmarks.metrics import budget, summary
from benchmarks.report_common import check_sizes, reference_data, write
from benchmarks.subset_report import load


class ReportTests(unittest.TestCase):
    def test_base_only_with_independent_control(self):
        n = d = 4096
        z = n*d
        root = 3*z//2
        key = dict(family='qwen3', layer=18, projection='o')
        info = dict(**key, u8s=dict(root=root, streams=[z]*4),
                    direct12=dict(root=root, streams=[root]*4),
                    joint=dict(exact_weights=5, resident=root+4*z))
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)
            (src/'r12').mkdir()
            (src/'slices.json').write_text('{}')
            write(src/'r12/placements.csv', [dict(**key, base_bytes=root)])
            write(src/'rates.csv', [dict(family='qwen3', layer=18, group='o', target=name,
                                         direct12_bytes=root, u8s_bytes=z)
                                    for name in list(MODELS['qwen3'])[1:]])
            ref = reference_data(src)
            with self.assertRaises(ValueError):
                check_sizes(ref, dict(info, direct12=info['u8s']), 'qwen3', 18, 'o', True)
            base, *variants = MODELS['qwen3']
            raw = [dict(family='qwen3', layer=18, group='o', reference=base, target=name,
                        method=method, bytes=z if method == 'u8s' else root, wrong=0)
                   for name in [base, *variants]
                   for method in (['r12'] if name == base else ['u8s', 'direct12'])]
            write(src/'rates.csv', raw)
            ref = reference_data(src)
            check_sizes(ref, info, 'qwen3', 18, 'o', True)
            write(src/'rates.csv', raw[1:])
            with self.assertRaisesRegex(ValueError, 'include-roots'):
                reference_data(src)

            path = src/'results.jsonl'
            meta = dict(files={'slices.json': ref[0]}, panels=[info], end_utc='utc',
                        seeds=[8201], cases=['0:1'], command=[
                            'subset_bench.py', '--out', str(path), '--samples', '1', '--controls',
                            '--families', 'qwen3', '--projections', 'o', '--cases', '0:1'])
            path.with_suffix('.meta.json').write_text(json.dumps(meta))
            records = []
            for method, active, resident in [('cublas', 2*z, 10*z), ('subset', root, root+4*z),
                                              ('direct12', root, 5*root)]:
                qref, q = budget(n, d, [1], active, [])
                sizes = dict(q_ref=qref, q=q, resident=resident, scratch=0)
                panel = dict(**sizes, n=n, d=d, route=method, parts=1, tile=16, projection='o',
                             max_rel_l2=0, max_abs=0)
                records.append(dict(**key, **sizes, **summary([10], [10], qref, q), seed=8201,
                                    method=method, panels=[panel], case='0:1', k=1, us=[10]))
            path.write_text(''.join(json.dumps(r)+'\n' for r in records))
            group, = load(path, ref)
            self.assertEqual(set(group), {'cublas', 'subset', 'direct12'})
            path.write_text(''.join(json.dumps(r)+'\n' for r in records[:-1]))
            with self.assertRaisesRegex(ValueError, 'Incomplete or extra methods'):
                list(load(path, ref))
