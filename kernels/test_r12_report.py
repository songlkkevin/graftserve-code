import unittest


class ReportTest(unittest.TestCase):
    def test_placement_counts_the_shared_base_once_even_without_requests(self):
        from r12_report import placement, MODELS
        sizes={}
        root,*leaves=MODELS['qwen3']
        sizes['qwen3',35,'gate_up',root,'r12']=(128,0,0)
        for m,b in zip(leaves,(299,100,100,101)):
            sizes['qwen3',35,'gate_up',m,'u8s']=(b,0,0)
            sizes['qwen3',35,'gate_up',m,'direct12']=(150,0,0)
        row=placement(sizes,'qwen3',35,'gate_up')
        self.assertEqual((row['layout'],row['shared'],row['independent'],row['selected']),
                         ('u8s',728,728,728))
        sizes['qwen3',35,'gate_up',leaves[0],'u8s']=(300,0,0)
        row=placement(sizes,'qwen3',35,'gate_up')
        self.assertEqual((row['layout'],row['shared'],row['independent'],row['selected']),
                         ('direct12',729,728,728))

    def test_independent_zip_control_only_charges_requested_models(self):
        from r12_report import verify_layout, MODELS
        from suite import bench_options
        from r12_suite import comparisons
        from zipserv_build import REVISION
        sizes={('qwen3',18,'gate_up',m,k):(n+i,0,0)
               for i,m in enumerate(MODELS['qwen3'])
               for k,n in [('r12',256),('u8s',192),('zip',300)]}
        args=bench_options(comparisons('qwen3')['subsets'])
        streams={'u8s':dict(root=256,streams=[193,194,195,196]),
                 'zip':dict(bytes={str(i):300+i for i in range(1,5)},bitwise=True,revision=REVISION)}
        verify_layout(args,streams,18,16,16,sizes)
        streams['zip']['bytes']['0']=300
        with self.assertRaises(ValueError):
            verify_layout(args,streams,18,16,16,sizes)
        args=bench_options(comparisons('qwen3')['compare2331'])
        verify_layout(args,streams,18,16,16,sizes)

    def test_offline_upload_cost_excludes_duplicate_roots(self):
        from r12_report import offline_rows
        part={'u8s':{'pack_upload_seconds':1.1, 'root':400, 'streams':[256,264,0,0]},
              'matched':{'pack_upload_seconds':.8}}
        meta={'by_layer':{'0':part,'18':part,'35':part}}
        rows=list(offline_rows('qwen3','rotate_down',meta))
        self.assertEqual(len(rows),3)
        self.assertEqual({r['root_bytes'] for r in rows},{400})
        self.assertEqual({r['delta_bytes'] for r in rows},{520})
        self.assertEqual({r['delta_pack_upload_check_s'] for r in rows},{1.1})
        self.assertEqual({r['matched_pack_upload_s'] for r in rows},{.8})
        with self.assertRaises(ValueError):
            part['u8s']['pack_upload_seconds']=-1
            list(offline_rows('qwen3','rotate_down',meta))

    def test_new_shape_runs_use_a_separate_seed_and_frozen_group(self):
        from metrics import case
        from r12_report import chosen
        from r12_suite import routes, SEEDS
        from suite import bench_options
        from widths import decode_plan
        runs=routes('qwen3')
        self.assertEqual(len(runs),12)
        for job,flags in runs.items():
            args=bench_options(flags)
            self.assertTrue(args.rotate and args.matched)
            self.assertNotIn(args.seed,SEEDS)
            for selection in args.cases:
                ids,rows=case(selection)
                n={'o':4096,'down':4096,'qkv':6144,'gate_up':24576}[args.projection]
                d=12288 if args.projection=='down' else 4096
                group=decode_plan(ids,rows,n,d)[0]
                for g in args.groups:
                    row=dict(job=job,case=selection,g=g,kind='fused',n=n,d=d)
                    self.assertEqual(chosen(row),g==group)

    def test_runtime_comparisons_cover_each_full_command(self):
        from metrics import case
        from r12_report import specs
        from r12_suite import comparisons
        from suite import bench_options
        plan=comparisons('llama')
        self.assertEqual(len(plan),6)
        for job,flags in plan.items():
            args=bench_options(flags)
            self.assertEqual(args.methods,['u8s','zip'])
            self.assertTrue(args.controls and args.prefetch and args.pack_x and args.block)
            self.assertEqual(args.zip_splits,[8])
            for selection in args.cases:
                ids,rows=case(selection)
                expected=[('native','cublas',1,1,0),
                          ('pad8' if min(rows)<8 else 'bitmap','zip',1,8,0),
                          ('fused','u8s',len(ids),4,2),
                          ('separate','u8s',1,4,4), ('materialize','u8s',1,1,0)]
                self.assertEqual(list(specs(args,selection,4096)),expected)

    def test_dense_base_control_uses_the_available_root_block(self):
        from r12_report import specs
        from r12_suite import study
        from suite import bench_options
        flags=bench_options(study('llama')['active'])
        for ids in ('0','01','012','0123','01234'):
            expected=(1,4,0) if len(ids)==3 else (len(ids),4,2)
            self.assertIn(('bf16','u8s',*expected),list(specs(flags,ids+':8',4096)))

    def test_only_counter_percentages_may_differ_by_roundoff(self):
        from r12_report import same_counters
        a=dict(counter='gs0',dram_read=2**33,dram_write=1024,kernels=4,
               dram_pct=80.31957903930132,sm_pct=18.44002084018866)
        b=dict(a,dram_pct=80.31957903930133,sm_pct=18.440020840188655)
        self.assertTrue(same_counters([a],[b]))
        empty=dict(a,kernels=0,dram_read=None,dram_write=None,dram_pct=None,sm_pct=None)
        self.assertTrue(same_counters([empty],[empty]))
        for bad in ([],[b,b],[{}],[dict(b,dram_read=2**33+1)],
                    [dict(b,sm_pct=None)],[dict(b,dram_pct=80.3196)],[dict(b,kernels=3)]):
            self.assertFalse(same_counters([a],bad))

    def test_physical_bytes_and_broken_escape_counts(self):
        from r12_report import parse_size
        def sample(layout,n,main,total,short,raw,wrong=0):
            return parse_size(dict(layout=layout,elements=n,main_bytes=main,bytes=total,
                                   short_escapes=short,raw_escapes=raw,wrong=wrong),n)
        self.assertEqual(sample('r12',256,384,400,0,1), (400,0,1))
        self.assertEqual(sample('u7s',256,232,248,0,2), (248,0,2))
        self.assertEqual(sample('u8sc',256,264,280,2,1), (280,2,1))
        for bad in [('u8s',256,256,260,1,0),('r12',256,384,392,0,1),
                    ('u8s',256,256,256,0,0,1), ('u8s',256,256,776,0,65),
                    ('u7s',256,224,224,0,0),('u8sc',256,264,260,-1,0)]:
            with self.assertRaises(ValueError):
                sample(*bad)

    def test_timing_reference_and_export_account_for_writes(self):
        from r12_report import check_time
        from metrics import summary
        values=[10.,12.,15.]
        record=dict(kind='export',resident=480,output_bytes=512,
                    q=992,q_ref=1024,us=values,max_abs=0.,max_rel_l2=0.,
                    **summary(values,values,1024,992))
        check_time(record,values,3)
        for bad in (dict(resident=479),dict(p50_us=10.),dict(max_abs=.01),dict(us=values[:2])):
            with self.assertRaises(ValueError):
                check_time({**record,**bad},values,3)

    def test_frozen_comparisons_have_no_best_of_sweep(self):
        from r12_report import chosen
        for name,n,m,expected in [('repeat2331',4,'1',4), ('repeat2331',4,'8',4),
                                  ('repeat2332',4,'1,2,4,1',4), ('joint2333',5,'8',5),
                                  ('active',3,'8',3), ('widths',4,'1',2)]:
            case='01234'[:n] if name=='active' else '1234' if n==4 else '01234'
            rows=[dict(kind='fused',case=case+':'+m,family='qwen3',g=g,method='u8s',job=name)
                  for g in range(1,6)]
            self.assertEqual([r['g'] for r in rows if chosen(r)],[expected])
