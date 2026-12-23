"""Fixed Decode cases. Each job uses a fresh process and saves its own provenance."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from counters import METRICS

HERE=Path(__file__).resolve().parent
FAMILIES=('qwen3','llama')
SMALL='1234:1 1234:2 1234:4 1234:8 1234:1,2,4,1'
PRIMARY='--groups 1 --splits 4 --unrolls 4 --block --pack-x --order 1'
BITMAP='--zip-splits 8'
PAIRS=' '.join(f'{i}{j}:{m}' for m in (1,8) for i in range(1,5) for j in range(i+1,5))


def bench_options(argv=None):
    """Shared by GPU execution and the offline check of the requested operator grid."""
    from layers import MODELS, GROUPS, LAYERS
    p=argparse.ArgumentParser(description="Time real checkpoint projections on one CUDA device.")
    p.add_argument('--manifest',type=Path,default=Path('slices.json'))
    p.add_argument('--cache',type=Path,default=Path('weights'))
    p.add_argument('--build',type=Path,default=Path('build'))
    p.add_argument('--out',type=Path,default=Path(os.getenv('GRAFTSERVE_RESULTS','.'))/'decode.jsonl')
    p.add_argument('--family',default='qwen3',choices=MODELS)
    p.add_argument('--layer',type=int)
    p.add_argument('--rotate',action='store_true',help='Alternate layers before every graph')
    p.add_argument('--projection',choices=GROUPS,default='gate_up')
    p.add_argument('--cases',nargs='+',
                   help='Model IDs and rows. Default 01234:1 with --joint, otherwise 1234:1')
    p.add_argument('--root',choices=['bf16','zip','r12'],default='bf16')
    p.add_argument('--methods',nargs='+',default=['c4','ans'])
    p.add_argument('--groups',type=int,nargs='+',choices=(1,2,3,4,5,8),default=[1,2,4])
    p.add_argument('--splits',type=int,nargs='+',default=[1,4,16])
    p.add_argument('--block',action='store_true')
    p.add_argument('--prefetch',action='store_true',help='Issue multiple main-stream loads before escapes')
    p.add_argument('--wg',action='store_true',help='Use Hopper WGMMA and shared X from the original input')
    p.add_argument('--order',choices=range(4),type=int,default=0)
    p.add_argument('--tile-n',type=int,choices=(16,32,64),default=16)
    p.add_argument('--pack-x',action='store_true')
    p.add_argument('--unrolls',type=int,nargs='+',choices=(0,1,2,4,8),default=[2])
    p.add_argument('--zip-splits',type=int,nargs='+',default=[1])
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--samples',type=int,default=31)
    p.add_argument('--seed',type=int,default=1221)
    p.add_argument('--counters',action='store_true',help='Emit NVTX-labelled launches instead of timings')
    p.add_argument('--controls',action='store_true',
                   help='Add comparison kernels. With --joint, use prior shared, per-variant and Direct12 paths')
    comparison=p.add_mutually_exclusive_group()
    comparison.add_argument('--joint', action='store_true',
                            help='Time one Direct12 + four U8S variants in a single buffer')
    comparison.add_argument('--matched', action='store_true',
                            help='Add the same-input BF16-root, legacy R12 and Direct12 controls')
    comparison.add_argument('--standalone', action='store_true',
                            help='Time lossless weight export against BF16 device copies')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args(argv)
    if a.cases is None:
        a.cases=['01234:1' if a.joint else '1234:1']
    from widths import BY_NAME
    if 3 in a.groups and (not a.prefetch or a.root!='r12' or set(a.methods)-{'zip'}!={'u8s'}):
        p.error('Group size three requires --root r12 --methods u8s --prefetch')
    if a.joint:
        from joint import plan
        from layers import expected_shapes, projection_shape
        from metrics import case
        layer = LAYERS[a.family][0] if a.layer is None else a.layer
        try:
            n, d = projection_shape(expected_shapes(a.family), layer, a.projection)
        except KeyError:
            p.error(f'Invalid layer {layer} for {a.family}')
        if (a.root!='r12' or a.methods!=['u8s'] or a.wg or d not in (4096,12288,14336)
                or a.tile_n!=16 or a.prefetch or a.pack_x or a.block):
            p.error('Use --joint --root r12 --methods u8s with no other kernel flags')
        if len(set(a.cases)) != len(a.cases):
            p.error('Duplicate joint case')
        for selection in a.cases:
            try:
                plan(n,*case(selection))
            except ValueError as exc:
                p.error(str(exc))
    if a.matched or a.standalone:
        from metrics import case
        warp = a.prefetch and a.pack_x and not a.wg and a.tile_n==16
        hopper = (a.wg and a.matched and not a.prefetch and not a.pack_x
                  and a.tile_n==64 and a.methods==['u8s'])
        if (a.root!='r12' or not a.block or a.controls or 'zip' in a.methods
                or not (warp or hopper) or (a.matched and 'u8s' not in a.methods)):
            p.error('Use --root r12 --block and either --prefetch --pack-x for widths '
                    'or --wg --tile-n 64 for matched U8S')
        for selection in a.cases:
            ids,rows=case(selection)
            if len(set(ids))!=len(ids) or (a.standalone and max(rows)!=1):
                p.error('Use distinct model IDs and one row per model for standalone export')
    if a.root!='r12' and (set(a.methods)&(set(BY_NAME)-{'u8s'})):
        p.error('width study requires --root r12')
    if a.root=='r12':
        if a.controls and set(a.methods)-{'u8s','zip'}:
            p.error('Use --matched or --standalone for other widths')
        if a.controls and a.prefetch:
            from metrics import case
            if not (a.block and a.pack_x and 'u8s' in a.methods and not a.wg
                    and a.tile_n==16 and all(max(case(c)[1])<=8 for c in a.cases)):
                p.error('Use --block --pack-x and up to eight rows for staged U8S controls')
        if set(a.methods)-set(BY_NAME)-{'zip'}:
            p.error('r12 requires fixed-width ULP streams')
        if set(a.methods)-{'u8s','zip'} and not a.prefetch:
            p.error('variable widths require --prefetch')
    if a.root=='zip' and set(a.methods)-{'c4','u8s','ans1','ans4','zip'}:
        p.error('Supported ZipServ-root deltas are c4, u8s, ans1 and ans4')
    if a.rotate and (a.layer is not None or 'zip' in a.methods or a.root=='zip'):
        p.error('rotate uses all layers and excludes the static launch parameters of ZipServ')
    if a.layer is None:
        a.layer=LAYERS[a.family][0]
    if min(a.splits+a.zip_splits)<1:
        p.error('Split counts must be positive')
    if min(a.samples,a.warmup,a.workers)<1:
        p.error('samples, warmup and workers must be positive')
    return a


def jobs(family):
    """Plans chosen before the validation runs. No picking the minimum across a sweep."""
    tasks={}

    def add(key,params,samples=51,seed=1221):
        tasks[key]=f'--family {family} --samples {samples} --warmup 20 {params} --seed {seed}'.split()

    for seed in range(1221,1226):
        add(f'repeat{seed}',f'--methods u8s {PRIMARY} --cases {SMALL}',101,seed)
    add('cross',f'--methods u8s ans4 zip {BITMAP} {PRIMARY} --cases {SMALL}')
    split=4 if family=='qwen3' else 1
    add('wide',f'--methods u8s ans4 zip {BITMAP} --groups 1 --splits {split} '
               '--unrolls 1 --pack-x --order 3 --cases 1234:16 1234:32')
    add('codec',f'--methods c4 ans ans1 ans2 ans4 ans8 u8 u8p u8s zip {BITMAP} {PRIMARY} '
                '--cases 1234:1 --controls',31)
    for order in (0,1):
        add(f'reuse{order}',f'--methods u8s c4 ans1 ans4 --groups 1 2 4 --splits 4 '
                             f'--unrolls 2 --block --order {order} --cases 1234:1',31)
    add('base', '--methods u8s ans4 --groups 1 2 4 --splits 4 --unrolls 0 --order 1')
    add('bitmap','--methods u8s ans4 --groups 1 2 4 --splits 4 --unrolls 0 --order 1 --root zip')
    add('r12', f'--methods u8s {PRIMARY} --root r12')
    add('pairs',f'--methods u8s zip {BITMAP} {PRIMARY} --cases 1:1 1:8 {PAIRS}')
    add('stress',f'--methods u8s zip {BITMAP} {PRIMARY} --cases 12341234:1 12341234:8')
    for ids in ['0','01','0123','01234']:
        add('root'+ids,f'--methods u8s zip {BITMAP} --groups {len(ids)} --splits 4 --unrolls 2 '
                       f'--block --pack-x --order 1 --cases {ids}:1 {ids}:8')
    for proj in ('gate_up','down','qkv','o'):
        add('rotate_'+proj,f'--methods u8s ans4 {PRIMARY} --rotate --projection {proj} '
                           '--cases 1234:1 1234:8')
    return tasks


def trials(family):
    """Post-baseline sweeps. Keep the original option order for auditing."""
    matched='--groups 1 --block --pack-x --order 1 --splits 4 --unrolls 4 --samples 51 --warmup 20'
    fast='--block --order 1 --pack-x --cases 1234:1 1234:8'
    single=f'--groups 1 --splits 4 --unrolls 4 {fast}'
    grid=f'--groups 1 2 4 --splits 2 4 8 16 --unrolls 1 2 4 {fast}'
    full='--cases 1234:1 1234:8 1234:16 1234:32 --samples 31 --warmup 15'
    read='--prefetch --block --order 1 --pack-x'
    panel=f'--methods direct12 u8s a8 --groups 1 --splits 1 --unrolls 1 2 4 {read}'
    wg='--methods direct12 u8s a8 --groups 1 --splits 1 --unrolls 4 8 --block --wg --tile-n 64'
    tasks={
        'side12':f'--methods direct12 u8s {matched} --cases 1:1 1:8 {PAIRS} {SMALL} 12341234:1 12341234:8',
        'root12':f'--methods direct12 {matched} --cases 0:1 0:8 01:1 01:8 0123:1 0123:8 01234:1 01234:8',
        'reg':f'--methods ans8r {grid} --samples 27 --warmup 12',
        'regfair':f'--methods u8s ans4 ans8 ans8r direct12 {single} --samples 51 --warmup 20',
        'anc':f'--methods a8 {grid} --samples 31 --warmup 15',
        'ancfair':f'--methods u8s a8 direct12 {single} 23:1 23:8 --samples 61 --warmup 20',
        'load':f'--methods a8 u8s direct12 --groups 1 --splits 1 4 --unrolls 2 4 8 {read} {full}',
    }
    for i in (2,4):
        tasks[f'pnl{i}']=f'{panel} --cases 1234:8 1234:16 1234:32 --samples 31 --warmup 15 --tile-n {16*i}'
    for order in (0,1):
        tasks[f'wg{order}']=f'{wg} --order {order} {full}'
    suffix=[] if family=='qwen3' else ['--family',family]
    return {k:v.split()+suffix for k,v in tasks.items()}


def confirmations(family):
    """Prospective repetitions. No historical tuning run belongs in this table."""
    return {f'match{seed}':(
        f'--family {family} --seed {seed} --samples 101 --warmup 20 '
        f'--methods u8s a8 direct12 zip {BITMAP} --prefetch --block --pack-x --order 1 '
        '--groups 1 --splits 4 --unrolls 8 --cases 1234:1 1234:8 1234:1,2,4,1'
    ).split() for seed in range(1221,1226)}


def select_plan(explore,confirm):
    if explore and confirm:
        raise ValueError('Select either trials or confirmations')
    return trials if explore else confirmations if confirm else jobs


def suite_flags(p):
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--trials',action='store_true',help='Separate optimization sweeps, including wg0/wg1')
    mode.add_argument('--confirm',action='store_true',help='Matched prefetch and ZipServ runs on one build')


def commands(out,key,args,profile):
    stem=out/(key+('_ncu' if profile else ''))
    labels=str(stem)+'.jsonl'
    cmd=[sys.executable,'-B','-u',str(HERE/'bench.py'),*args]
    if not profile:
        return [[*cmd,'--out',labels]]
    raw=str(stem)+'.csv'
    return [
        ['ncu','--nvtx','--profile-from-start','off','--cache-control','none',
         '--clock-control','none','--print-nvtx-rename','kernel','--metrics',METRICS,
         '--page','raw','--csv','--print-units','base','--log-file',raw,
         *cmd,'--counters','--out',labels],
        [sys.executable,'-B',str(HERE/'counters.py'),labels,raw,str(stem)+'.counts']
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--family',choices=FAMILIES,nargs='+',default=FAMILIES)
    p.add_argument('--jobs',nargs='+')
    suite_flags(p)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    plan=select_plan(a.trials,a.confirm)
    if a.jobs and set(a.jobs)-set(plan('qwen3')):
        p.error('Unknown job, choose from '+', '.join(plan('qwen3')))
    failures=[]
    for family in a.family:
        tasks=plan(family)
        for job in a.jobs or tasks:
            key=job+family[0] if a.trials else family+'_'+job
            for cmd in commands(a.out,key,tasks[job],a.profile):
                print(shlex.join(cmd),flush=True)
                if not a.dry_run:
                    a.out.mkdir(parents=True,exist_ok=True)
                    if subprocess.run(cmd).returncode:
                        failures.append(key)
                        break
    if failures:
        raise SystemExit('Failed: '+', '.join(failures))


if __name__=='__main__':
    main()
