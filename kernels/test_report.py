import unittest

from metrics import summary


def sample(**other):
    r=dict(case='12:1',family='qwen3',layer=18,projection='gate_up',n=16,d=256,
           method='u8s',kind='fused',base='bf16',block=True,pack_x=False,order=1,
           synthetic=False,g=1,split=4,unroll=4,scratch=0,max_abs=0.02,max_rel_l2=0.002,
           us=[21.,22.,23.],q_ref=17472,resident=16500,q=17588)
    r.update(summary([19.,20.,21.],r['us'],r['q_ref'],r['q']))
    r.update(other)
    return r


class ReportTest(unittest.TestCase):
    def test_cpu_tables_do_not_require_a_gpu_manifest_or_timing_folder(self):
        import csv
        from pathlib import Path
        import tempfile
        from layers import MODELS
        from decode_report import METHODS, ADDITIONAL, export_rates
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            source=out/'sizes.csv'
            with source.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow('family reference target layer group method elements bytes bpw wrong'.split())
                for i,m in enumerate(MODELS['qwen3']):
                    for method in (METHODS+ADDITIONAL if i else ['anchor','r12']):
                        w.writerow(['qwen3','qwen3',m,'18','gate_up',method,4096,6144,12,0])
            export_rates(out,[source],[],False,False)
            self.assertEqual(len((out/'rates.csv').read_text().splitlines()),5)
            self.assertEqual(len((out/'capacity.csv').read_text().splitlines()),2)
            with self.assertRaises(ValueError):
                export_rates(out,[source],[],True,True)

    def test_cannot_pool_different_builds_in_paired_repeats(self):
        from decode_report import check_builds
        a=dict(binaries={'decode.so':'1'},sources={'decode.cu':'a'},sm_count=78,
               gpu='NVIDIA H20',cuda='12.1',cublas=120604,torch='2.1.2')
        check_builds([a,dict(a,seed=2)],False)
        for changed in [dict(sources={'decode.cu':'b'}),dict(binaries={'decode.so':'2'})]:
            with self.assertRaises(ValueError):
                check_builds([a,dict(a,**changed)],False)
            check_builds([a,dict(a,**changed)],True)
        with self.assertRaises(ValueError):
            check_builds([a,dict(a,cublas=120100)],True)

    def test_zip_cpu_matches_direct_and_shared_h20_buffer_sizes(self):
        from layers import MODELS
        from decode_report import zip_sizes
        names=list(MODELS['qwen3'])
        records=[dict(family='qwen3',reference=names[0],target=m,layer='18',group='gate_up',
                      elements='4096',method='zip',bytes='5708',wrong='0',bpw='11.1484375',
                      max_sign='4096',max_full='0',start='116') for m in names]
        cap=[dict(family='qwen3',layer=18,projection='gate_up',elements=4096)]
        leaves=[dict(r) for r in records[1:]]
        direct=dict(cap[0],method='zip',base=None,root=5708,leaf1=5708,leaf2=5708,leaf3=5708,leaf4=5708)
        fused=dict(cap[0],method='u8s',base='zip',root=5728)
        zip_sizes(records,leaves,cap,[direct,fused])
        self.assertEqual(cap[0]['zip_all'],5708*5)
        self.assertEqual(cap[0]['zip_four'],5708*4)
        self.assertEqual(leaves[0]['zip_bytes'],5708)
        for invalid in (records[:-1],records+[records[0]],[dict(records[0],wrong='1'),*records[1:]]):
            with self.assertRaises(ValueError):
                zip_sizes(invalid,leaves,cap,[])
        with self.assertRaises(ValueError):
            zip_sizes(records,leaves,cap,[dict(fused,root=5708)])
        with self.assertRaises(ValueError):
            zip_sizes(records,leaves,cap,[dict(direct,leaf1=5709)])
        records[1].update(bytes='',wrong='',bpw='',max_sign='',max_full='',start='')
        zip_sizes(records,leaves,cap,[])
        self.assertIsNone(cap[0]['zip_all'])
        self.assertIsNone(cap[0]['zip_four'])
        self.assertIsNone(leaves[0]['zip_bytes'])

    def test_projection_grid_checks_exact_model_membership_and_tensor_sizes(self):
        from layers import MODELS, LAYERS
        from linear import projection_sizes
        from decode_report import validate_rates
        table=[dict(family=f,reference=next(iter(names)),target=t,layer=str(layer),
                    group=group,elements=str(n))
               for f,names in MODELS.items() for (layer,group),n in projection_sizes(f).items()
               for t in list(names)[1:]]
        self.assertEqual(len(table),1088)
        validate_rates(table,True)
        sample=[r for r in table if int(r['layer']) in LAYERS[r['family']]]
        self.assertEqual(len(sample),96)
        validate_rates(sample,False)
        for partial in (sample,table[1:],table+[table[0]],
                        [dict(table[0],elements=17),*table[1:]],
                        [dict(table[0],target='unknown'),*table[1:]]):
            with self.assertRaises(ValueError):
                validate_rates(partial,True)

    def test_plan_rejects_missing_operators_or_changed_workload(self):
        from decode_report import audit_operators
        args='--methods u8s --groups 1 --splits 4 --unrolls 4 --block --pack-x --order 1 --cases 12:1'.split()
        r=sample(n=24576,d=4096,models=['qwen3-dolci','qwen3-guard'])
        ref=dict(r,method='cublas',kind='native',base=None,split=1,unroll=0,block=False)
        audit_operators(args,[r,ref])
        for changed in [dict(g=2),dict(order=0),dict(layer=0),dict(d=2048),
                        dict(models=list(reversed(r['models']))),dict(base='r12'),
                        dict(unroll=1),dict(block=False),dict(pack_x=True),dict(tile_n=32)]:
            with self.assertRaises(ValueError):
                audit_operators(args,[ref,dict(r,**changed)])
        for subset in [[ref],[r],[r,ref,ref],[r,ref,dict(r,kind='separate')]]:
            with self.assertRaises(ValueError):
                audit_operators(args,subset)

    def test_only_one_leaf_format_is_charged_in_the_capacity_estimate(self):
        from decode_report import placement
        root={'elements':'100','anchor_bytes':155,'r12_bytes':151}
        leaves=[dict(elements='100',u8s_bytes=x,ans1_bytes=80,
                     a8_bytes=x,direct12_bytes=151) for x in (105,105,245,145)]
        sizes=placement(root,leaves)
        self.assertEqual(sizes['a8_all'],755)
        self.assertEqual(sizes['a8_four'],700)
        self.assertEqual(sizes['mixed_all'],661)
        self.assertEqual(sizes['mixed_four'],606)
        self.assertEqual(sizes['direct12_all'],755)
        self.assertEqual(sizes['mixed_direct'],'3')
        self.assertEqual(sizes['a8_pairs_smaller'],0)
        self.assertEqual(sizes['a8_triples_smaller'],0)
        self.assertEqual(placement(root,[leaves[0]]*4)['a8_triples_smaller'],4)
        with self.assertRaises(ValueError):
            placement(root,leaves[:3])
        # If the sidecar overhead exceeds the remaining savings, stay independent.
        sizes=placement(root,[dict(leaves[2],a8_bytes=150),*([leaves[2]]*3)])
        self.assertEqual(sizes['mixed_all'],755)
        self.assertEqual(sizes['mixed_four'],604)
        self.assertEqual(sizes['mixed_direct'],'1234')

    def test_filename_and_arguments_are_part_of_the_audit(self):
        from suite import jobs, trials
        from decode_report import audit_job
        self.assertEqual(audit_job('llama_cross',jobs('llama')['cross'],False),('llama','cross'))
        self.assertEqual(audit_job('wg1q',trials('qwen3')['wg1'],True),('qwen3','wg1'))
        with self.assertRaises(ValueError):
            audit_job('wg1q',trials('llama')['wg1'],True)
        with self.assertRaises(ValueError):
            audit_job('wg1q',trials('qwen3')['wg0'],True)
        with self.assertRaises(ValueError):
            audit_job('qwen3_typo',jobs('qwen3')['cross'],False)

    def test_audit_layout_uses_actual_buffers_and_full_catalog(self):
        from decode_report import layout
        row=sample(method='a8',case='12:1',base='anchor',resident=4096+5300+5500)
        meta={'a8':dict(root=6300,streams=[5300,5500,4900,8200])}
        data=layout(row,meta)
        self.assertEqual(data['all_five'],30200)
        self.assertEqual(data['four_leaves'],4096+5300+5500+4900+8200)
        self.assertEqual(layout(dict(row,case='012:1',resident=17100),meta),data)
        with self.assertRaises(ValueError):
            layout(dict(row,resident=17100),meta)
        direct=layout(dict(row,method='direct12',base=None,resident=10800),{'direct12':meta['a8']})
        self.assertEqual(direct['all_five'],30200)
        self.assertEqual(direct['four_leaves'],23900)
        z={'zip':{'bytes':{'0':6210,'1':6080,'2':6081},'bitwise':True}}
        self.assertIsNone(layout(dict(row,method='zip',resident=12161),z))
        z['zip']['bitwise']=False
        with self.assertRaises(ValueError):
            layout(dict(row,method='zip',resident=12161),z)

    def test_recompute_budget_and_times_from_raw_records(self):
        from decode_report import check
        check(sample(),[19.,20.,21.])
        for bad in [dict(q=17472),dict(p50_us=10),dict(synthetic=True),dict(max_rel_l2=0.02),
                    dict(speedup=1.2),dict(us=[1.,2.]),dict(scratch=-1),dict(max_abs=-1),
                    dict(us=[21.,22.,float('inf')]),dict(p95_us=float('nan'))]:
            with self.assertRaises(ValueError):
                check(sample(**bad),[19.,20.,21.])

    def test_counter_rows_must_match_the_timed_operator(self):
        from decode_report import signature
        self.assertEqual(signature(sample()),signature(sample(counter='gs000001',us=[])))
        for bad in [dict(g=2),dict(block=False),dict(split=2),dict(q=123),
                    dict(projection='down'),dict(kind='separate'),dict(layer=0),
                    dict(tile_n=32),dict(prefetch=True),dict(wg=True)]:
            self.assertNotEqual(signature(sample()),signature(sample(**bad)))

    def test_rates_detect_missing_and_conflicting_layouts(self):
        from decode_report import rate_table
        x=dict(family='qwen3',reference='R',target='T',layer='0',group='o',
               method='x',elements='16',bytes='20',bpw='10',wrong='0')
        y=dict(x,method='y',bytes='24',bpw='12')
        self.assertEqual(rate_table([x,x,y],['x','y'])[0]['x_bytes'],20)
        for invalid in [[x],[x,dict(x,bytes='22',bpw='11'),y],[x,dict(y,wrong='1')],
                        [dict(x,bytes='0',bpw='0'),y]]:
            with self.assertRaises(ValueError):
                rate_table(invalid,['x','y'])
