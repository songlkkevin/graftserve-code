import unittest


class SuiteTest(unittest.TestCase):
    def test_confirmations_match_the_prefetch_grid_and_keep_new_results_separate(self):
        from suite import confirmations, bench_options, jobs
        from decode_report import audit_job
        from metrics import plans, case
        for family in ('qwen3','llama'):
            suite=confirmations(family)
            self.assertFalse(set(suite)&set(jobs(family)))
            self.assertEqual(len(suite),5)
            for seed in range(1221,1226):
                key='match'+str(seed)
                a=bench_options(suite[key])
                self.assertEqual((a.family,a.seed,a.warmup,a.samples),(family,seed,20,101))
                self.assertEqual(a.methods,['u8s','a8','direct12','zip'])
                self.assertEqual(a.zip_splits,[8])
                self.assertEqual(a.cases,['1234:1','1234:8','1234:1,2,4,1'])
                label=family+'_'+key
                self.assertEqual(audit_job(label,suite[key],False,True),(family,key))
                with self.assertRaises(ValueError):
                    audit_job(label,suite[key],False)
                for selection in a.cases:
                    ids,rows=case(selection)
                    for method in a.methods[:-1]:
                        candidate=plans(method,ids,rows,4096,a.splits[0],a.groups[0],a.unrolls,
                                        a.block,a.pack_x,0,a.tile_n,a.prefetch,a.wg)
                        self.assertEqual(candidate,[(8,True)])

    def test_exploration_is_separate_and_can_replay_the_exact_cli(self):
        from suite import jobs, trials
        a=trials('qwen3')
        b=trials('llama')
        self.assertEqual(set(a),set(b))
        self.assertTrue(set(a).isdisjoint(jobs('qwen3')))
        self.assertEqual(sum('--wg' in v for v in a.values()),2)
        for key,args in a.items():
            self.assertEqual(b[key],args+['--family','llama'])
            self.assertIn('--samples',args)
            self.assertIn('--warmup',args)
        self.assertIn('1234:1,2,4,1',a['side12'])
        self.assertIn('34:8',a['side12'])
        self.assertIn('01234:1',a['root12'])
        self.assertIn('ans8r',a['regfair'])
        self.assertIn('a8',a['ancfair'])
        self.assertIn('--prefetch',a['load'])
        for i in (0,1):
            args=a[f'wg{i}']
            self.assertEqual(args[args.index('--order')+1],str(i))

    def test_fixed_plans(self):
        from suite import jobs
        for family in ('qwen3','llama'):
            items=jobs(family)
            self.assertEqual(len(items),len(set(items)))
            repeat=[a for k,a in items.items() if k.startswith('repeat')]
            self.assertEqual(len(repeat),5)
            self.assertEqual(len({tuple(a[:a.index('--seed')]) for a in repeat}),1)
            self.assertEqual({a[a.index('--seed')+1] for a in repeat},set(map(str,range(1221,1226))))
            for a in repeat:
                for k,v in {'--groups':'1','--unrolls':'4','--splits':'4','--order':'1'}.items():
                    self.assertEqual(a[a.index(k)+1],v)
                self.assertIn('1234:1,2,4,1',a)
            self.assertEqual(sum('--rotate' in a for a in items.values()),4)
            for k,a in items.items():
                self.assertEqual(a[a.index('--family')+1],family)
                if '--rotate' in a:
                    self.assertNotIn('zip',a)

    def test_profile_preserves_options_and_has_separate_filenames(self):
        from pathlib import Path
        from suite import jobs, commands
        args=jobs('llama')['cross']
        run,=commands(Path('out'),'cross',args,False)
        ncu,join=commands(Path('out'),'cross',args,True)
        self.assertNotIn('--counters',run)
        self.assertIn('--counters',ncu)
        self.assertEqual(ncu[0],'ncu')
        self.assertNotEqual(run[-1],ncu[-1])
        self.assertEqual(join[-3],ncu[-1])
        self.assertTrue(join[-1].endswith('.counts'))
