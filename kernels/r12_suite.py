"""Matched H20 trials of a Direct12 base. Keep calibration separate from timing."""
import argparse
from itertools import combinations
from pathlib import Path
import shlex
import subprocess

from suite import FAMILIES, SMALL, commands
from widths import BY_NAME


SEEDS = range(2331,2336)
ROUTE_SEEDS = range(2431,2434)
PROFILE = ('repeat'+str(SEEDS[0]),'widths','export','wide','active')
STANDARD = '--prefetch --pack-x'
PRIMARY = '--groups 2 4 --splits 4 --unrolls 2'
FOUR = '1234:1 1234:8'


def study(family):
    jobs={}
    def add(key,options,cases=FOUR,methods='u8s',seed=SEEDS[0],samples=51):
        mode='--standalone' if key=='export' else '--matched'
        flags=STANDARD if key!='wgmma' else '--wg --tile-n 64'
        jobs[key]=(f'--family {family} --root r12 --block --order 1 {mode} {flags} '
                   f'--methods {methods} {options} --cases {cases} '
                   f'--warmup 20 --samples {samples} --seed {seed}').split()

    for seed in SEEDS:
        add('repeat'+str(seed),PRIMARY,SMALL,seed=seed,samples=101)
        add('joint'+str(seed),'--groups 5 --splits 4 --unrolls 2',
            '01234:1 01234:2 01234:4 01234:8 01234:1,1,2,4,1',seed=seed,samples=101)
    for key in ('widths','export'):
        add(key,'--groups 2 --splits 4 --unrolls 2',FOUR if key=='widths' else '1234:1',
            ' '.join(BY_NAME),samples=101)
    add('wide','--groups 1 2 --splits 1 --unrolls 2 4','1234:16 1234:32')
    add('wgmma','--groups 1 --splits 1 --unrolls 4 8','1234:16 1234:32')
    add('active','--groups 1 2 3 4 5 --splits 4 --unrolls 2',
        ' '.join(f'{ids}:{m}' for m in (1,8) for ids in ('0','01','012','0123','01234')))
    for k in (1,2,3):
        cases=' '.join(''.join(ids)+f':{m}' for m in (1,8) for ids in combinations('1234',k))
        add(f'k{k}',f'--groups {k} --splits 4 --unrolls {4 if k==1 else 2}',cases)
    for group in ('gate_up','down','qkv','o'):
        add('rotate_'+group,PRIMARY+f' --rotate --projection {group}')
    return jobs


def comparisons(family):
    """Additional same-input controls. Requires the optional ZipServ build."""
    def flags(groups,cases,seed):
        return (f'--family {family} --root r12 --block --order 1 --controls {STANDARD} '
                f'--methods u8s zip --zip-splits 8 --groups {groups} --splits 4 --unrolls 2 '
                f'--cases {cases} --warmup 20 --samples 101 --seed {seed}').split()
    cases=f'{FOUR} 1234:1,2,4,1 01234:1 01234:8 01234:1,1,2,4,1'
    jobs={f'compare{s}':flags('4 5',cases,s) for s in SEEDS}
    subsets=' '.join(''.join(ids)+f':{m}' for m in (1,8) for k in (2,3)
                     for ids in combinations('1234',k))
    jobs['subsets']=flags('2 3',subsets,SEEDS[0])
    return jobs


def routes(family):
    """Validate the shape policy separately from the first rotation."""
    jobs={}
    for seed in ROUTE_SEEDS:
        for proj in ('gate_up','qkv','down','o'):
            jobs[f'route_{proj}_{seed}']=(
                f'--family {family} --root r12 --block --order 1 --matched {STANDARD} '
                f'--methods u8s {PRIMARY} --rotate --projection {proj} --cases {FOUR} '
                f'--warmup 20 --samples 51 --seed {seed}').split()
    return jobs


def profile_jobs(plan):
    if plan==comparisons:
        return ('compare'+str(SEEDS[0]),)
    if plan==routes:
        return tuple(name for name in routes(FAMILIES[0]) if name.endswith('_'+str(ROUTE_SEEDS[0])))
    return PROFILE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--family',nargs='+',choices=FAMILIES,default=FAMILIES)
    p.add_argument('--profile',action='store_true')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--comparisons',action='store_true',
                      help='Run per-model, full materialization and ZipServ controls separately')
    mode.add_argument('--routes',action='store_true',help='Validate the projection shape policy')
    p.add_argument('--jobs',nargs='+')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    plan=comparisons if a.comparisons else routes if a.routes else study
    names=list(plan(FAMILIES[0]))
    profile=profile_jobs(plan)
    if a.jobs and set(a.jobs)-set(names):
        p.error('Expected jobs from '+', '.join(names))
    if not a.dry_run:
        a.out.mkdir(parents=True,exist_ok=True)
    for name in a.jobs or (profile if a.profile else names):
        for family in a.family:
            key=family+'_'+name
            argv=plan(family)[name]
            for cmd in commands(a.out,key,argv,a.profile):
                print(shlex.join(cmd),flush=True)
                if not a.dry_run:
                    subprocess.run(cmd,check=True)


if __name__=='__main__':
    main()
