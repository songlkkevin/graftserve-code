"""Audit the fixed H20 jobs and independently checked CPU stream lengths."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from counters import aggregate
from decode_report import check, KEY, TIME, COUNTS
from layers import MODELS, LAYERS, projection_sizes, projection_shape, expected_shapes
from metrics import case, plans, summary, budget, x_height
from r12_suite import SEEDS, ROUTE_SEEDS, study, comparisons, routes, profile_jobs
from suite import FAMILIES, bench_options
from widths import BY_NAME, decode_plan


def table(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def write(path, rows):
    rows=list(rows)
    if not rows:
        raise ValueError('Empty table '+str(path))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def parse_size(row,n):
    code=row['layout']
    root=code=='r12'
    main=n*3//2 if root else BY_NAME[code].main_bytes(n)
    short,raw,size=map(int,(row['short_escapes'],row['raw_escapes'],row['bytes']))
    if (int(row['elements'])!=n or int(row['wrong']) or main!=int(row['main_bytes'])
            or min(short,raw)<0 or (short and code!='u8sc')
            or (short+raw)*(8 if root else 4)>n
            or main+short*4+raw*(16 if root else 8)!=size):
        raise ValueError('Inconsistent physical stream '+str(row))
    return size,short,raw


def read_sizes(path,reference):
    sizes={}
    expected={}
    for f in FAMILIES:
        for (i,p),n in projection_sizes(f).items():
            for j,m in enumerate(MODELS[f]):
                for layout in BY_NAME if j else ['r12']:
                    expected[f,i,p,m,layout]=n
    for r in table(path):
        key=r['family'],int(r['layer']),r['projection'],r['model'],r['layout']
        if key not in expected:
            raise ValueError(f'Unexpected or duplicate stream {key}')
        sizes[key]=parse_size(r,expected.pop(key))
    if expected:
        raise ValueError(f'Missing {len(expected)} streams')
    # Cross-check all shared roots and unchanged U8S streams. The older
    # full-model pass also supplies the independent Direct12 control.
    for path,root in [(reference/'rates.csv',False),(reference/'capacity.csv',True)]:
        seen=set()
        kind='r12' if root else 'u8s'
        for r in table(path):
            f=r['family']
            key=(f,int(r['layer']),r['projection' if root else 'group'],
                 next(iter(MODELS[f])) if root else r['target'])
            if key in seen or int(r[kind+'_bytes'])!=sizes[key+(kind,)][0]:
                raise ValueError(f'Existing byte counts disagree at {key}')
            seen.add(key)
            sizes[key+('direct12',)]=(int(r['r12_bytes' if root else 'direct12_bytes']),0,0)
            sizes[key+('zip',)]=(int(r['zip_root' if root else 'zip_bytes']),0,0)
        if len(seen)!=sum(k[-1]==kind for k in sizes):
            raise ValueError('Incomplete previous rates')
    return sizes


def totals(sizes,f):
    acc=defaultdict(int)
    for (fam,i,p,m,code),(n,short,raw) in sizes.items():
        if fam==f:
            acc[m,code]+=n
            acc[m,code,'short']+=short
            acc[m,code,'raw']+=raw
    return acc


def capacities(sizes):
    for f in FAMILIES:
        root,*leaves=MODELS[f]
        n=sum(projection_sizes(f).values())
        t=totals(sizes,f)
        a=t[root,'r12']
        for code in BY_NAME:
            for model in [*leaves,'all']:
                names=leaves if model=='all' else [model]
                b=sum(t[m,code] for m in names)
                count=len(names)*n
                short=sum(t[m,code,'short'] for m in names)
                raw=sum(t[m,code,'raw'] for m in names)
                yield dict(family=f,base=root,target=model,layout=code,base_elements=n,base_bytes=a,
                           base_bpw=8*a/n,delta_elements=count,delta_bytes=b,delta_bpw=8*b/count,
                           short_tuples=short,raw_tuples=raw,escape_pct=400*(short+raw)/count,
                           shared=a+b,dense_base=2*n+b,all_bf16=2*(n+count),
                           independent=a+sum(t[m,'direct12'] for m in names))


def workloads(sizes):
    """Sum bytes over all linear layers. Each variant combination is real."""
    for f in FAMILIES:
        names=list(MODELS[f])
        n=sum(projection_sizes(f).values())
        t=totals(sizes,f)
        for root in (False,True):
            for k in range(0 if root else 1,len(names)):
                for leaves in combinations(range(1,len(names)),k):
                    ids=((0,) if root else ())+leaves
                    a=t[names[0],'r12']
                    b=sum(t[names[i],'u8s'] for i in leaves)
                    independent=sum(t[names[i],'direct12'] for i in ids)
                    yield dict(family=f,models='+'.join(names[i] for i in ids),active_base=root,
                               k=len(ids),shared=a+b,independent=independent,dense_base=2*n+b,
                               bf16=2*n*len(ids),saving_vs_independent=1-(a+b)/independent)


def placement(sizes,f,layer,projection):
    """Independent reconstruction of the optional storage cap, without timings."""
    root,*leaves=MODELS[f]
    def size(name,method):
        return sizes[f,layer,projection,name,method][0]
    base=size(root,'r12')
    shared=base+sum(size(m,'u8s') for m in leaves)
    independent=base+sum(size(m,'direct12') for m in leaves)
    return dict(family=f,layer=layer,projection=projection,base_bytes=base,shared=shared,
                independent=independent,layout='direct12' if independent<shared else 'u8s',
                selected=min(shared,independent))


def route_rows(rows,sizes):
    """Flag the previously timed kernel selected if the offline cap is enabled."""
    for r in repeats(rows,ROUTE_SEEDS):
        layout=placement(sizes,r['family'],r['layer'],r['projection'])['layout']
        yield dict(**r,limited=r['primary'] if layout=='u8s' else r['kind']=='independent')


def check_time(r,ref,n):
    if len(r['us'])!=n or len(ref)!=n:
        raise ValueError('Missing events')
    if r['kind']!='export':
        check(r,ref)
        return
    if (r['q']!=r['resident']+r['output_bytes'] or r['q_ref']!=2*r['output_bytes']
            or r['max_abs'] or r['max_rel_l2'] or not all(0<v<math.inf for v in r['us']+ref)):
        raise ValueError('Incorrect standalone accounting')
    for k,v in summary(ref,r['us'],r['q_ref'],r['q']).items():
        if not math.isclose(v,r[k],rel_tol=1e-9):
            raise ValueError('Bad export timing '+k)


def chosen(r):
    """The fixed comparison policies. Times are never used for selection."""
    job=r['job']
    ids,rows=case(r['case'])
    if r['kind']!='fused':
        return False
    if job=='widths':
        return r['g']==2
    if job=='wide':
        return r['g']==(2 if max(rows)==16 and r['family']=='qwen3' else 1)
    if job=='wgmma':
        return False
    if job.startswith('route_'):
        return r['g']==decode_plan(ids,rows,r['n'],r['d'])[0]
    return r['g']==len(ids)


def specs(a,selection,d):
    """Rebuild the list independently of the event log, including each control."""
    ids,rows=case(selection)
    if a.standalone:
        for method in ['copy',*a.methods]:
            yield ('export',method,1,1,0)
        return
    yield ('native','cublas',1,1,0)
    if a.controls:
        yield ('pad8' if min(rows)<8 else 'bitmap','zip',1,8,0)
        yield ('fused','u8s',len(ids),4,2)
        yield ('separate','u8s',1,4,4)
        yield ('materialize','u8s',1,1,0)
        return
    u=8 if max(rows)<=8 else 4
    if ids[0]==0 and len(ids) in (1,2,4,5) and max(rows)<=8 and d%128==0:
        yield ('bf16','u8s',len(ids),4,2)
    else:
        yield ('bf16','u8s',1,4,0 if 0 in ids else u)
    if 0 in ids:
        yield ('legacy','u8s',1,4,0)
    else:
        yield ('legacy','u8s',1 if len(ids)%2 else 2,8,2)
    yield ('independent','direct12',1,4,u)
    for method in a.methods:
        for g in a.groups:
            for s in a.splits:
                for unroll,_ in plans(method,ids,rows,d,s,g,a.unrolls,a.block,a.pack_x,
                                      32,a.tile_n,a.prefetch,a.wg):
                    yield ('fused',method,g,s,unroll)


def verify_layout(a,part,layer,n,d,sizes):
    names=list(MODELS[a.family])
    active={i for selection in a.cases for i in case(selection)[0]}
    def size(m,code):
        return sizes[a.family,layer,a.projection,m,code][0]
    for method in a.methods:
        data=part[method]
        if method=='zip':
            from zipserv_build import REVISION
            expected={str(i):size(names[i],method) for i in active}
            if not data['bitwise'] or data['revision']!=REVISION or data['bytes']!=expected:
                raise ValueError('ZipServ buffers differ from the independently checked streams')
            continue
        expected=[size(name,method) if i in active else 0 for i,name in enumerate(names) if i]
        if data['root']!=size(names[0],'r12') or data['streams']!=expected:
            raise ValueError(f'Device and offline sizes differ at {a.family} {layer} {method}')
    if a.matched:
        # The harness reuses the shared root tensor, even in variants-only jobs.
        expected=[size(m,'direct12') if not i or i in active else 0 for i,m in enumerate(names)]
        if part['matched']['bf16_root']!=2*n*d or part['matched']['independent']!=expected:
            raise ValueError('Control metadata does not match the CPU pass')


def validate(r,a,part,n,d):
    ids,rows=case(r['case'])
    kind,method=r['kind'],r['method']
    dense=2*n*d*len(ids)
    if (r['family']!=a.family or r['projection']!=a.projection or (r['n'],r['d'])!=(n,d)
            or r['models']!=[list(MODELS[a.family])[i] for i in ids] or r['synthetic']
            or len(ids)!=len(set(ids))):
        raise ValueError('Wrong layer shape, family or model list')
    base=None
    if method in ('cublas','copy'):
        resident=dense
    elif method=='zip':
        resident=sum(part['zip']['bytes'][str(i)] for i in ids)
    elif kind=='independent':
        resident=sum(part['matched']['independent'][i] for i in ids)
    else:
        base='bf16' if kind=='bf16' else 'r12'
        root=2*n*d if kind=='bf16' else part[method]['root']
        resident=root+sum(part[method]['streams'][i-1] for i in ids if i)
    pack=r['unroll']>0 and max(rows)>1 and not (kind=='fused' and a.wg)
    tmp=2*len(ids)*d*x_height(max(rows)) if pack else 0
    if kind=='separate':
        tmp=2*d*sum(x_height(m) for m in rows if m>1)
    if method=='zip':
        tmp=2*sum(8*n*r['split']+(8*d+(8-m)*n if m<8 else 0) for m in rows)
    if kind=='materialize':
        tmp=dense
    if not r['unroll'] and kind in ('legacy','bf16'):
        tmp=4*sum(rows)*n*r['split']
    if (r['order']!=a.order or r['base']!=base or r['resident']!=resident
            or r['pack_x']!=pack or r['block']!=bool(r['unroll']) or r['scratch']!=tmp
            or r['wg']!=(kind=='fused' and a.wg)
            or r['tile_n']!=(a.tile_n if kind=='fused' else 16)
            or r['prefetch']!=(a.prefetch if kind in ('fused','separate') else
                               kind=='independent' or (kind=='bf16' and 0 not in ids))):
        raise ValueError(f'Incorrect configuration or working set in {r["case"]} {kind}')
    if a.standalone:
        if r['output_bytes']!=dense or r['q']!=resident+dense or r['q_ref']!=dense*2:
            raise ValueError('Wrong standalone output size')
    elif budget(n,d,rows,resident+(2*dense if kind=='materialize' else 0),[])!=(r['q_ref'],r['q']):
        raise ValueError('Inconsistent projection bytes')
    if not (0<=r['max_abs']<math.inf and 0<=r['max_rel_l2']<=0.004):
        raise ValueError('Projection failed numerical check')


def same_counters(actual,saved):
    """Python versions round duration-weighted sums differently. Bytes are exact."""
    if len(actual)!=len(saved):
        return False
    for a,b in zip(actual,saved):
        if a.keys()!=b.keys():
            return False
        for key,v in a.items():
            if v==b[key]:
                continue
            if (key not in ('dram_pct','sm_pct') or v is None or b[key] is None
                    or not math.isclose(v,b[key],rel_tol=0,abs_tol=1e-12)):
                return False
    return True


def audit_job(path,name,flags,sizes,index,profile=False):
    a=bench_options(flags)
    stem=path.stem
    meta=json.loads(path.with_suffix('.meta.json').read_text())
    argv=[*flags,*(['--counters'] if profile else []),'--out']
    if (meta['argv'][1:-1]!=argv or Path(meta['argv'][-1]).name!=path.name
            or meta['index']!=index or 'H20' not in meta['gpu']
            or not {'pack.so','decode.so','width.so','hopper.so'}<=meta['binaries'].keys()):
        raise ValueError('Unexpected command, device or manifest '+stem)
    records=[json.loads(line) for line in path.read_text().splitlines()]
    grouped=defaultdict(list)
    if profile:
        if any(r['us'] for r in records):
            raise ValueError('Event and profiling runs must be separate')
        with path.with_suffix('.csv').open() as f:
            records=aggregate(records,f)
        saved=[json.loads(line) for line in path.with_suffix('.counts').read_text().splitlines()]
        if not same_counters(records,saved):
            raise ValueError('Nsight Compute aggregation changed')
    for r in records:
        grouped[r['layer'],r['case']].append(r)
    out=[]
    for layer in (LAYERS[a.family] if a.rotate else [a.layer]):
        n,d=projection_shape(expected_shapes(a.family),layer,a.projection)
        part=meta['by_layer'][str(layer)] if a.rotate else meta
        verify_layout(a,part,layer,n,d,sizes)
        for selection in a.cases:
            group=grouped.pop((layer,selection),[])
            expected=list(specs(a,selection,d))
            by_id={(r['kind'],r['method'],r['g'],r['split'],r['unroll']):r for r in group}
            if len(group)!=len(by_id) or set(by_id)!=set(expected):
                raise ValueError(f'Incomplete or repeated candidates at {stem} {selection} {layer}')
            ref=by_id[expected[0]]['us']
            for key in expected:
                r=by_id[key]
                validate(r,a,part,n,d)
                if not profile:
                    check_time(r,ref,a.samples)
                fields=KEY+(COUNTS if profile else TIME)
                row=dict(job=name,seed=a.seed,samples=0 if profile else a.samples,
                         **{k:r[k] for k in fields})
                row['primary']=chosen(row)
                row['output_tbps']=(r['output_bytes']/r['p50_us']/1e6
                                    if a.standalone and not profile else None)
                out.append(row)
    if grouped:
        raise ValueError('Unexpected layers or cases')
    return meta,out


def repeats(data,seeds=SEEDS):
    groups=defaultdict(list)
    for r in data:
        if r['job'].startswith(('repeat','joint','compare','route_')):
            key=(r['family'],r['layer'],r['projection'],r['case'],r['kind'],r['method'],r['g'])
            groups[key].append(r)
    for key,rows in sorted(groups.items()):
        if sorted(r['seed'] for r in rows)!=list(seeds):
            raise ValueError('Bad repeats '+str(key))
        row=rows[0]
        cols='family layer projection case kind method base g split unroll primary resident q q_ref scratch'.split()
        out={k:row[k] for k in cols}
        if not all(all(r[k]==v for k,v in out.items()) for r in rows):
            raise ValueError('Repeated runs have different parameters or budgets')
        stats='ref_us p50_us p95_us speedup tbps ref_tbps eta goal_us'.split()
        yield dict(**out,**{k:median(r[k] for r in rows) for k in stats},
                   min_speedup=min(r['speedup'] for r in rows),
                   max_speedup=max(r['speedup'] for r in rows),
                   wins=sum(r['speedup']>1 for r in rows),runs=len(rows))


def offline_rows(family,job,meta):
    """Per-layout preparation on the H20 host. The base was packed earlier."""
    args=bench_options(study(family)[job])
    for layer in LAYERS[family] if args.rotate else [args.layer]:
        part=meta['by_layer'][str(layer)] if args.rotate else meta
        matched=part['matched']['pack_upload_seconds'] if args.matched else None
        for method in args.methods:
            record=part[method]
            elapsed=record['pack_upload_seconds']
            if not (0<=elapsed<math.inf and (matched is None or 0<=matched<math.inf)):
                raise ValueError('Invalid offline time')
            yield dict(job=job,family=family,layer=layer,projection=args.projection,
                       method=method,root_bytes=record['root'],delta_bytes=sum(record['streams']),
                       delta_pack_upload_check_s=elapsed,matched_pack_upload_s=matched)


def audit(path,sizes,index,profile,plan=study):
    provenance=None
    times,traffic,offline=[],[],[]
    for f in FAMILIES:
        jobs=plan(f)
        profiled=profile_jobs(plan)
        for name in jobs:
            for counters in ([False,True] if profile and name in profiled else [False]):
                key=f+'_'+name+('_ncu' if counters else '')
                meta,rows=audit_job(path/(key+'.jsonl'),name,jobs[name],sizes,index,counters)
                fingerprint={k:meta[k] for k in ('gpu','sm_count','torch','cuda','cublas','index','sources','binaries')}
                if provenance is None:
                    provenance=fingerprint
                elif fingerprint!=provenance:
                    raise ValueError(f'Operator, hardware or build changed at {key}')
                (traffic if counters else times).extend(rows)
                if plan==study and not counters:
                    offline.extend(offline_rows(f,name,meta))
    if traffic:
        # Each profile must correspond to one independently timed launch.
        keys=('job',*KEY)
        timed={tuple(r[k] for k in keys) for r in times if r['job'] in profiled}
        if len(timed)!=len(traffic) or timed!={tuple(r[k] for k in keys) for r in traffic}:
            raise ValueError('Mismatched counter workload')
    return provenance,times,traffic,offline


def export(path,rates,reference,out,profile,controls=None,route_path=None):
    sizes=read_sizes(rates,reference)
    index=hashlib.sha256((reference/'slices.json').read_bytes()).hexdigest()
    provenance,times,traffic,offline=audit(path,sizes,index,profile)
    def additional(folder,plan):
        extra,rows,hardware,_=audit(folder,sizes,index,profile,plan)
        # The optional Python harness can be added after the primary run.
        # Require identical GPU libraries, input manifest and device.
        if any(provenance[k]!=extra[k] for k in provenance if k not in ('sources','binaries')):
            raise ValueError('Comparison device or input differs from primary')
        for lib in ('pack.so','width.so','decode.so','hopper.so'):
            if provenance['binaries'][lib]!=extra['binaries'][lib]:
                raise ValueError('Changed GPU build '+lib)
        if plan==comparisons and 'zip.so' not in extra['binaries']:
            raise ValueError('Missing ZipServ binary')
        return rows,hardware
    if route_path:
        route_data,route_traffic=additional(route_path,routes)
    if controls:
        comparison,profiled=additional(controls,comparisons)
        primary={(r['family'],r['seed'],r['case']):r for r in times if r['primary'] and
                 r['job'].startswith(('repeat','joint'))}
        for r in comparison:
            if r['primary'] and r['job'].startswith('compare'):
                ref=primary[r['family'],r['seed'],r['case']]
                if any(r[k]!=ref[k] for k in [*KEY,'max_abs','max_rel_l2']):
                    raise ValueError('Primary and comparison projections disagree')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'widths.csv',capacities(sizes))
    write(out/'workloads.csv',workloads(sizes))
    write(out/'placements.csv',(placement(sizes,f,i,p) for f in FAMILIES
                                for i,p in sorted(projection_sizes(f))))
    write(out/'repeats.csv',repeats(times))
    write(out/'timings.csv',times)
    write(out/'offline.csv',offline)
    if traffic:
        write(out/'traffic.csv',traffic)
    if route_path:
        write(out/'routes.csv',route_rows(route_data,sizes))
        if route_traffic:
            write(out/'route_traffic.csv',route_traffic)
        print(f'Checked {len(route_data)} shape trials and {len(route_traffic)} profiles')
    if controls:
        write(out/'comparisons.csv',comparison)
        write(out/'comparison_repeats.csv',repeats(comparison))
        if profiled:
            write(out/'comparison_traffic.csv',profiled)
        print(f'Checked {len(comparison)} comparisons and {len(profiled)} profiles')
    print(f'Checked {len(times)} timings and {len(traffic)} profiles on {provenance["gpu"]}')
    return provenance


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--rates',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True,help='Prior rates, capacity and slices index')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--comparisons',type=Path,help='Optional raw per-model and ZipServ controls')
    p.add_argument('--routes',type=Path,help='Optional fresh projection rotations')
    a=p.parse_args()
    export(a.raw,a.rates,a.reference,a.out,a.profile,a.comparisons,a.routes)
