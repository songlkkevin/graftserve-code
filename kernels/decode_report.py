"""Audit Decode measurements and export compact tables. All sizes are bytes."""
import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import statistics

from counters import aggregate
from metrics import budget, case, summary, resident, plans, control_plan
from suite import FAMILIES, bench_options, select_plan, suite_flags


KEY=('family layer projection case synthetic n d method kind base g split unroll block pack_x order '
     'tile_n prefetch wg resident scratch q q_ref').split()
DEFAULTS={'tile_n':16,'prefetch':False,'wg':False}
TIME='ref_us p50_us p95_us speedup ref_tbps tbps goal_us eta max_abs max_rel_l2'.split()
COUNTS='kernels dram_read dram_write dram_pct sm_pct'.split()
METHODS='c4 ans ans1 ans2 ans4 ans8 u8 u8p u8s'.split()
ADDITIONAL='ans8r a8 direct12'.split()


def signature(r):
    data={**DEFAULTS,**r}
    return tuple(data[k] for k in KEY)


def layout(r,part):
    """Validate active bytes against actual stream sizes and report full residency."""
    ids,_=case(r['case'])
    size=r['n']*r['d']
    method=r['method']
    if method=='cublas':
        sizes=[2*size]*5
    elif method=='zip':
        if not part['zip']['bitwise']:
            raise ValueError('Unverified ZipServ weights')
        sizes=[part['zip']['bytes'].get(str(i),0) for i in range(5)]
    else:
        sizes=[part[method]['root'],*part[method]['streams']]
    independent=method in ('cublas','zip','direct12')
    def cost(models):
        if independent:
            return sum(sizes[i] for i in models)
        return resident(method,sizes[0],[sizes[i] if i else 0 for i in models],size)
    if len(sizes)!=5 or any(not sizes[i] for i in ids) or cost(ids)!=r['resident']:
        raise ValueError('Active encoding size disagrees with packer metadata')
    if not all(sizes):
        return None
    return dict(family=r['family'],layer=r['layer'],projection=r['projection'],elements=size,
                method=method,base=r['base'],root=sizes[0],**{f'leaf{i}':sizes[i] for i in range(1,5)},
                four_leaves=cost(range(1,5)),all_five=sum(sizes))


def check(r,ref):
    ids,rows=case(r['case'])
    n,d=r['n'],r['d']
    qref,q=budget(n,d,rows,r['resident'],[])
    if r['kind']=='materialize':
        q+=4*len(ids)*n*d
    if (qref!=r['q_ref'] or q!=r['q'] or min(r['resident'],r['scratch'])<0
            or r['synthetic']!=(len(ids)!=len(set(ids)))):
        raise ValueError('Traffic, resident bytes or workload label disagree')
    if (not 0<=r['max_rel_l2']<=.004 or not 0<=r['max_abs']<math.inf
            or len(r['us'])!=len(ref) or not ref or not all(0<t<math.inf for t in r['us']+ref)):
        raise ValueError('Bad numeric check or event count')
    for k,v in summary(ref,r['us'],qref,q).items():
        if not math.isclose(r[k],v,rel_tol=1e-9):
            raise ValueError('Event data disagree for '+k)


def rate_table(data,methods):
    fields='family reference target layer group elements'.split()
    rows={}
    for r in data:
        m=r['method']
        if m not in methods:
            continue
        idx=tuple(r[k] for k in fields)
        row=rows.setdefault(idx,dict(zip(fields,idx)))
        size=int(r['bytes'])
        if (size<=0 or int(r['elements'])<=0 or int(r['wrong']) or row.get(m+'_bytes',size)!=size or
                not math.isclose(8*size/int(r['elements']),float(r['bpw']))):
            raise ValueError('Size or round-trip failure for '+str(idx))
        row[m+'_bytes']=size
    columns=fields+[m+'_bytes' for m in methods]
    if not rows or any(set(row)!=set(columns) for row in rows.values()):
        raise ValueError('Missing layout in rate records')
    return [{k:rows[i][k] for k in columns} for i in sorted(rows)]


def validate_rates(table,all_layers):
    from layers import MODELS, LAYERS, projection_sizes
    expected={(family,next(iter(names)),name,i,g,n)
              for family,names in MODELS.items() for (i,g),n in projection_sizes(family).items()
              if all_layers or i in LAYERS[family] for name in list(names)[1:]}
    for r in table:
        key=(r['family'],r['reference'],r['target'],int(r['layer']),r['group'],int(r['elements']))
        if key not in expected:
            raise ValueError(f'Unexpected or duplicate projection {key}')
        expected.remove(key)
    if expected:
        raise ValueError(f'Missing {len(expected)} projections including {next(iter(expected))}')


def placement(root,leaves):
    """Compare one copy of each leaf. This is an offline byte estimate only."""
    n=int(root['elements'])
    if len(leaves)!=4 or any(int(r['elements'])!=n for r in leaves):
        raise ValueError('Expected four distinct, equally shaped targets')
    anchor,independent=root['anchor_bytes'],root['r12_bytes']
    fixed=[r['a8_bytes'] for r in leaves]
    direct=[r['direct12_bytes'] for r in leaves]
    u8s=2*n+sum(r['u8s_bytes'] for r in leaves)
    small=2*n+sum(r['ans1_bytes'] for r in leaves)
    ids=[i for i in range(4) if direct[i]<=fixed[i]]
    mixed=sum(map(min,fixed,direct))
    if len(ids)==4 or anchor+mixed>=independent+sum(direct):
        ids=list(range(4))
        full=independent+sum(direct)
        four=sum(direct)
    else:
        full=anchor+mixed
        four=n+mixed
    def smaller(k):
        return sum(n+sum(fixed[i]-direct[i] for i in subset)<0
                   for subset in combinations(range(4),k))
    return dict(anchor_bytes=anchor,r12_bytes=independent,bf16_all=10*n,bf16_four=8*n,
                ans1_all=small,u8s_all=u8s,a8_all=anchor+sum(fixed),a8_four=n+sum(fixed),
                direct12_all=independent+sum(direct),direct12_four=sum(direct),
                mixed_all=full,mixed_four=four,mixed_direct=''.join(str(i+1) for i in ids),
                a8_pairs_smaller=smaller(2),a8_triples_smaller=smaller(3))


def capacities(roots,table,catalog):
    """Cross-check CPU sizes against H20 buffers, including the C4 guard."""
    from layers import MODELS
    lookup=lambda r:(r['family'],int(r['layer']),r['group'])
    groups=defaultdict(dict)
    for row in table:
        group=groups[lookup(row)]
        if row['target'] in group:
            raise ValueError('Duplicate projection')
        group[row['target']]=row
    bases={lookup(r):r for r in roots}
    if set(bases)!=set(groups) or len(bases)!=len(roots):
        raise ValueError('Missing or duplicate root projection')
    result=[]
    for key,root in sorted(bases.items()):
        family,layer,projection=key
        ref,*names=MODELS[family]
        if (set(groups[key])!=set(names) or root['target']!=ref or root['reference']!=ref or
                any(r['reference']!=ref for r in groups[key].values())):
            raise ValueError(f'Unexpected family members in {key}')
        leaves=[groups[key][name] for name in names]
        result.append(dict(family=family,layer=layer,projection=projection,elements=root['elements'],
                           **placement(root,leaves)))
    for row in catalog:
        method=row['method']
        if method not in METHODS+ADDITIONAL:
            continue
        key=(row['family'],int(row['layer']),row['projection'])
        n=int(bases[key]['elements'])
        root_bytes={'anchor':bases[key]['anchor_bytes'],'r12':bases[key]['r12_bytes'],
                    'bf16':2*n,None:bases[key]['r12_bytes']}.get(row['base'])
        if n!=row['elements'] or (root_bytes is not None and root_bytes!=row['root']):
            raise ValueError(f'CPU and GPU root disagree for {key}, {method}')
        for i,name in enumerate(list(MODELS[key[0]])[1:],1):
            size=groups[key][name][method+'_bytes']+(12 if method=='c4' else 0)
            if size!=row[f'leaf{i}']:
                raise ValueError(f'CPU and GPU streams disagree for {key}, {name}, {method}')
    return result


def zip_sizes(records,table,capacity,catalog):
    """Only contiguous top-seven exponent sets work with the pinned GPU decoder."""
    from layers import MODELS
    def key(r):
        return r['family'],int(r['layer']),r.get('group',r.get('projection'))
    sizes={}
    expected={(*key(r),name):int(r['elements']) for r in capacity for name in MODELS[r['family']]}
    for r in records:
        idx=(*key(r),r['target'])
        n=int(r['elements'])
        if (expected.pop(idx,None)!=n or r['reference']!=next(iter(MODELS[r['family']]))
                or r['method']!='zip'):
            raise ValueError(f'Wrong or repeated ZipServ matrix {idx}')
        if all(r[k]=='' for k in ('bytes','bpw','wrong','max_sign','max_full','start')):
            sizes[idx]=None
            continue
        size=int(r['bytes'])
        payload=size-3*n//8-40*(n//4096)-36
        if (int(r['wrong']) or not math.isclose(size*8/n,float(r['bpw'])) or n%4096
                or not 0<=int(r['start'])<=248 or payload<n or payload%16
                or not 0<=int(r['max_sign'])<=4096 or int(r['max_sign'])%16
                or not 0<=int(r['max_full'])<=4096 or int(r['max_full'])%8):
            raise ValueError(f'Invalid ZipServ round trip {idx}')
        sizes[idx]=size
    if expected:
        raise ValueError('Incomplete ZipServ projection coverage')
    def buffers(r):
        return [sizes[(*key(r),name)] for name in MODELS[r['family']]]
    for r in catalog:
        if r['method']=='zip' and buffers(r)!=[r[k] for k in ('root','leaf1','leaf2','leaf3','leaf4')]:
            raise ValueError('ZipServ GPU sizes disagree with CPU')
        # Seven array offsets plus the exponent base replace three scalars.
        if r['base']=='zip' and buffers(r)[0]!=r['root']-20:
            raise ValueError('ZipServ root size disagrees with the 32-byte directory')
    for r in capacity:
        root,*leaves=buffers(r)
        r.update(zip_root=root,zip_four=sum(leaves) if all(leaves) else None,
                 zip_all=root+sum(leaves) if root and all(leaves) else None)
    for r in table:
        r['zip_bytes']=sizes[(*key(r),r['target'])]


def csv_out(path,rows):
    if not rows:
        return
    with path.open('w',newline='') as dest:
        out=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        for row in rows:
            out.writerow({k:format(v,'.9g') if isinstance(v,float) else v for k,v in row.items()})


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def audit_job(label,args,explore,confirm=False):
    plan=select_plan(explore,confirm)
    if explore:
        family={'q':'qwen3','l':'llama'}.get(label[-1])
        job=label[:-1]
    else:
        family,job=label.split('_',1)
    if family not in FAMILIES or plan(family).get(job)!=args:
        raise ValueError('Unexpected job or arguments for '+label)
    return family,job


def audit_operators(args,records):
    """A valid file name and sample count cannot detect an entire missing case."""
    from layers import MODELS, LAYERS, expected_shapes, projection_shape
    a=bench_options(args)
    names=list(MODELS[a.family])
    shapes=expected_shapes(a.family)
    code={'bf16':0,'zip':16,'r12':32}[a.root]
    fields=('family layer projection n d case models order method kind base '
            'g split unroll block pack_x tile_n prefetch wg').split()
    expected=set()
    for layer in LAYERS[a.family] if a.rotate else [a.layer]:
        n,d=projection_shape(shapes,layer,a.projection)
        for selection in a.cases:
            ids,rows=case(selection)
            request=(a.family,layer,a.projection,n,d,selection,tuple(names[i] for i in ids),a.order)

            def add(m,kind,g,s,u=0,block=False,pack=False):
                base=None if m in ('cublas','zip','direct12') else 'anchor' if m=='a8' else a.root
                tail=(a.tile_n,a.prefetch,a.wg) if kind=='fused' else (16,False,False)
                expected.add(request+(m,kind,base,g,s,u,block,pack)+tail)

            add('cublas','native',1,1)
            for m in a.methods:
                if m=='zip':
                    for s in a.zip_splits:
                        add(m,'pad8' if min(rows)<8 else 'bitmap',1,s)
                    continue
                for g in a.groups:
                    for s in a.splits:
                        if d%((256 if m.startswith('ans') else 16)*s):
                            continue
                        for u,block in plans(m,ids,rows,d,s,g,a.unrolls,a.block,a.pack_x,
                                             code,a.tile_n,a.prefetch,a.wg):
                            pack=bool(a.pack_x and u and (m=='u8v' or max(rows)>1 and (
                                      m in ('u8s','direct12') or block and m in ('a8','u8p','ans8r'))))
                            add(m,'fused',g,s,u,block,pack)
                if a.controls:
                    g=max((i for i in a.groups if i<=4 and len(ids)%i==0),default=1)
                    s,u,block,pack=control_plan(m,ids,rows,d,code)
                    add(m,'separate',1,s,u,block,pack)
                    add(m,'materialize',g,s)
    for r in records:
        row={**DEFAULTS,**r,'models':tuple(r['models'])}
        match=tuple(row[k] for k in fields)
        if match not in expected:
            raise ValueError(f'Unexpected or duplicate candidate {match}')
        expected.remove(match)
    if expected:
        raise ValueError(f'Missing {len(expected)} candidates including {next(iter(expected))}')


def check_builds(records,explore):
    fields=['gpu','sm_count','cuda','cublas','torch']
    if not explore:
        fields.extend(['binaries','sources'])
    if not records:
        raise ValueError('No benchmark records')
    for r in records[1:]:
        for k in fields:
            if r[k]!=records[0][k]:
                raise ValueError(f'Inconsistent {k} across jobs')


def collect(paths,index,explore=False,confirm=False):
    timed,traffic,meta,catalog={},{},{},{}
    offline=[]
    # The same run may be spread over several downloads or in a single
    # archive. File names identify jobs independently of those directories.
    for path in sorted(paths,key=lambda p:p.name):
        stem=path.stem
        if stem in meta:
            raise ValueError(f'Duplicate job {stem}')
        info=json.loads(path.with_suffix('.meta.json').read_text())
        records=lines(path)
        if info['index']!=index or not records:
            raise ValueError(f'Wrong manifest or empty data in {stem}')
        prof=stem.endswith('_ncu')
        label=stem[:-4] if prof else stem
        args=info['argv'][1:-2]
        if prof:
            if args.pop()!='--counters':
                raise ValueError(f'Not a counter run {stem}')
            with path.with_suffix('.csv').open() as f:
                records=aggregate(records,f)
            if records!=lines(path.with_suffix('.counts')):
                raise ValueError(f'Raw Nsight data disagree for {stem}')
        family,job=audit_job(label,args,explore,confirm)
        audit_operators(args,records)
        key=lambda r:(job,signature(r))
        target=traffic if prof else timed
        refs={(r['layer'],r['case']):r['us'] for r in records if r['kind']=='native'}
        samples=int(args[args.index('--samples')+1])
        seed=int(args[args.index('--seed')+1]) if '--seed' in args else 1221
        for r in records:
            if r['family']!=family or key(r) in target:
                raise ValueError(f'Bad or duplicate operator in {stem}')
            part=info['by_layer'][str(r['layer'])] if 'by_layer' in info else info
            sizes=layout(r,part)
            if sizes is not None:
                idx=(family,r['layer'],r['projection'],r['method'],str(r['base']))
                if catalog.setdefault(idx,sizes)!=sizes:
                    raise ValueError(f'Inconsistent buffer sizes in {stem}')
            if not prof:
                check(r,refs[r['layer'],r['case']])
                if len(r['us'])!=samples:
                    raise ValueError('Incomplete sample set')
            target[key(r)]=r
        if not prof:
            for layer,part in info.get('by_layer',{records[0]['layer']:info}).items():
                for m,p in part.items():
                    if not isinstance(p,dict):
                        continue
                    for name in ('pack_upload_seconds','pack_upload_verify_seconds'):
                        if name in p:
                            offline.append(dict(job=job,family=family,layer=layer,projection=records[0]['projection'],
                                                method=m,includes_verify=int('verify' in name),seconds=p[name]))
        meta[stem]=dict(job=job,rows=len(records),seed=seed,utc=info['utc'],sha256=digest(path),
                        index=info['index'],binaries=info['binaries'],sources=info['sources'],
                        gpu=info['gpu'],torch=info['torch'],
                        cuda=info['cuda'],cublas=info['cublas'],sm_count=info['sm_count'])
    check_builds(list(meta.values()),explore)
    if set(traffic)-set(timed):
        raise ValueError('Hardware counters have no matching timed kernel')
    for (job,sig),r in timed.items():
        label=job+r['family'][0] if explore else r['family']+'_'+job
        if label+'_ncu' in meta:
            if (job,sig) not in traffic or meta[label]['binaries']!=meta[label+'_ncu']['binaries']:
                raise ValueError('Mismatched binary or incomplete counter coverage for '+label)
    return timed,traffic,offline,meta,[catalog[i] for i in sorted(catalog)]


def export_rates(root,rate_paths,catalog,complete,all_layers):
    """The CPU byte audit also works in a fresh directory with no GPU files."""
    rates=[]
    for p in rate_paths:
        with p.open() as f:
            rates.extend(csv.DictReader(f))
    extended=any(r['method'] in ADDITIONAL for r in rates)
    if all_layers and not extended:
        raise ValueError('Expected all linear layouts')
    table=rate_table(rates,METHODS+ADDITIONAL if extended else METHODS)
    if complete or all_layers:
        validate_rates(table,all_layers)
    if extended:
        roots=rate_table(rates,['anchor','r12'])
        capacity=capacities(roots,table,catalog)
        zip_rows=[r for r in rates if r['method']=='zip']
        if zip_rows:
            zip_sizes(zip_rows,table,capacity,catalog)
        csv_out(root/'capacity.csv',capacity)
    csv_out(root/'rates.csv',table)


def export(root,paths,rate_paths,complete=False,explore=False,all_layers=False,confirm=False):
    index=digest(root/'slices.json')
    timed,traffic,offline,meta,catalog=collect(paths,index,explore,confirm)
    if complete:
        for family in FAMILIES:
            for job in select_plan(explore,confirm)(family):
                label=job+family[0] if explore else family+'_'+job
                if label not in meta:
                    raise ValueError('Missing job '+label)
    # All rows are retained. Pooling events across seeds would mix different
    # random inputs. Report medians of the five independently paired runs.
    repeats=defaultdict(list)
    times=[]
    ctr=[]
    for key,r in sorted(timed.items()):
        job,sig=key
        out=dict(job=job,**dict(zip(KEY,sig)))
        times.append(dict(out,samples=len(r['us']),**{k:r[k] for k in TIME}))
        if key in traffic:
            ctr.append(dict(out,**{k:traffic[key][k] for k in COUNTS}))
        if confirm or job.startswith('repeat') and r['kind']=='fused':
            repeats[sig].append(r)
    rollup=[]
    for sig,rows in sorted(repeats.items()):
        if complete and len(rows)!=5:
            raise ValueError('Incomplete repeat block')
        rollup.append(dict(zip(KEY,sig),runs=len(rows),wins=sum(r['speedup']>1 for r in rows),
                           min_speedup=min(r['speedup'] for r in rows),max_speedup=max(r['speedup'] for r in rows),
                           **{k:statistics.median(r[k] for r in rows) for k in TIME[:-2]},
                           **{k:max(r[k] for r in rows) for k in TIME[-2:]}))
    if rate_paths:
        export_rates(root,rate_paths,catalog,complete,all_layers)
    prefix='trial_' if explore else 'confirm_' if confirm else ''
    for name,rows in [('timings',times),('traffic',ctr),('repeats',rollup),('offline',offline),
                      ('catalog',catalog)]:
        csv_out(root/(prefix+name+'.csv'),rows)
    print(f'{len(times)} timed operators, {sum(x["samples"] for x in times)} events, '
          f'{len(ctr)} matched counter records from {len(meta)} jobs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='Output directory, with verified slices.json for GPU runs')
    p.add_argument('--rates',type=Path,nargs='+')
    p.add_argument('--all-layers',action='store_true',help='Verify the full linear.py output against every projection')
    p.add_argument('--complete',action='store_true')
    suite_flags(p)
    p.add_argument('folders',type=Path,nargs='*')
    args=p.parse_args()
    if args.all_layers and not args.rates:
        p.error('--all-layers requires --rates')
    if args.folders:
        export(args.out,[f for d in args.folders for f in d.glob('*.jsonl')],args.rates,
               args.complete,args.trials,args.all_layers,args.confirm)
    elif args.rates and not args.trials and not args.confirm:
        args.out.mkdir(parents=True,exist_ok=True)
        export_rates(args.out,args.rates,[],args.complete,args.all_layers)
    else:
        p.error('Provide a GPU job folder or --rates for an offline size audit')
