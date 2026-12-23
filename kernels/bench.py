"""Time real checkpoint projections on one CUDA device with interleaved CUDA graphs."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import random
import subprocess
import sys
import time

import numpy as np
import torch

from engine import Engine, Packed, bf16
from layers import matrix, MODELS, LAYERS
from suite import bench_options
from metrics import case, budget, summary, plans, control_plan, replay_order


def check_output(ys,refs):
    worst=peak=0.
    for y,r in zip(ys,refs):
        err=y.float()-r
        rel=(err.norm()/r.norm().clamp_min(1.e-20)).item()
        ab=err.abs().max().item()
        if not (math.isfinite(rel) and rel<=0.004 and ab<=0.01*r.abs().max().item()+1.e-6):
            raise ValueError(f'Incorrect projection: relative L2={rel}, max abs={ab}')
        worst=max(worst,rel)
        peak=max(peak,ab)
    return worst,peak


def capture(fn):
    # Capture exactly one complete projection for each independent input.
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        fn()
    return graph


def time_graphs(entries,warmup,samples,seed,layers):
    rng=random.Random(seed)
    variants=len(entries)//layers
    for _ in range(warmup):
        for i in replay_order(layers,variants,rng):
            entries[i]['graph'].replay()
    torch.cuda.synchronize()
    events=[]
    for _ in range(samples):
        for i in replay_order(layers,variants,rng):
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            entries[i]['graph'].replay()
            end.record()
            events.append((i,begin,end))
    torch.cuda.synchronize()
    for i,b,e in events:
        entries[i]['record']['us'].append(round(b.elapsed_time(e)*1000,4))


def export_candidates(args, eng, packed, weights, ids, metadata, ysize):
    """Compare writing a full dense matrix with copying that many BF16 bytes."""
    entries=[]
    for name in ['copy',*packed]:
        if name=='copy':
            out=[torch.empty_like(t) for t in weights]
            def fn(dst=out,src=weights):
                for y,x in zip(dst,src):
                    y.copy_(x)
            size=ysize
        else:
            active=packed[name].select([i-1 for i in ids])
            fn=active.unpack_command(1,1)
            out=fn.out
            size=active.size
        graph=capture(fn)
        graph.replay()
        if not all(torch.equal(y.view(torch.int16),w.view(torch.int16)) for y,w in zip(out,weights)):
            raise ValueError(f'{name}: non-exact standalone weight export')
        rec=dict(**metadata, method=name, kind='export', base=None if name=='copy' else 'r12',
                 g=1,split=1,unroll=0,tile_n=16,prefetch=False,wg=False,order=args.order,
                 block=False,pack_x=False,resident=size,q=size+ysize,q_ref=2*ysize,scratch=0,
                 output_bytes=ysize,max_rel_l2=0.,max_abs=0.,us=[])
        entries.append(dict(record=rec,graph=graph,fn=fn,outputs=out))
    return entries


def matched_controls(eng, host, want, shared, streams, workers, meta):
    start=time.monotonic()
    raw=torch.from_numpy(eng.packer.root(host[0])).to('cuda')
    exact=[None]*4
    with ThreadPoolExecutor(workers) as pool:
        for i,data in zip(want[1:],pool.map(lambda i:eng.packer.pack('r12',host[i],None),want[1:])):
            exact[i-1]=torch.from_numpy(data).to('cuda')
    meta['matched']=dict(independent=[shared.numel(),*[t.numel() if t is not None else 0 for t in exact]],
                         bf16_root=raw.numel(),pack_upload_seconds=time.monotonic()-start)
    return {'bf16':Packed(eng,'u8s',host[0].shape,raw,streams),
            'independent':Packed(eng,'direct12',host[0].shape,shared,exact)}


def candidates(args, eng, host, originals, packed, zipped, controls, selection):
    ids,rows=case(selection)
    names=list(MODELS[args.family])
    n,d=host[0].shape
    ysize=2*n*d*len(ids)
    # A repeated model is a labelled stress test with separate buffers.
    repeated=[m in ids[:j] for j,m in enumerate(ids)]
    weights=[originals[i].clone() if r else originals[i] for i,r in zip(ids,repeated)]
    metadata=dict(case=selection,models=[names[i] for i in ids],synthetic=any(repeated),
                  family=args.family,layer=args.layer,projection=args.projection,n=n,d=d)
    if args.standalone:
        return export_candidates(args,eng,packed,weights,ids,metadata,ysize)
    gen=torch.Generator(device='cuda').manual_seed(args.seed)
    x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16,generator=gen) for m in rows]
    refs=[xi.float() @ wi.float().T for xi,wi in zip(x,weights)]
    qref=budget(n,d,rows,0,[])[0]
    entries=[]

    def add(method,fn,ys,g,s,size,scratch,ref=None,kind='fused',extra=0,u=0):
        fn()
        rel,ab=check_output(ys,refs)
        if ref is not None:
            for y,z in zip(ys,ref):
                if not torch.equal(y.view(torch.int16),z.view(torch.int16)):
                    raise ValueError(f'{method}, G={g}, split={s}: disagree with identical dense reduction')
        graph=capture(fn)
        graph.replay()
        check_output(ys,refs)
        rec=dict(**metadata,method=method,kind=kind,g=g,split=s,unroll=u,
                 tile_n=args.tile_n if kind=='fused' else 16,prefetch=args.prefetch and kind=='fused',
                 wg=args.wg and kind=='fused',
                 base='anchor' if method=='a8' else args.root if method in packed and method!='direct12' else None,
                 order=args.order,
                 block=getattr(fn,'block',False),pack_x=getattr(fn,'packed_x',None) is not None,resident=size,
                 q=qref-ysize+size+extra,q_ref=qref,scratch=scratch,
                 max_rel_l2=rel,max_abs=ab,us=[])
        entries.append(dict(record=rec,graph=graph,fn=fn,outputs=ys))

    cublas=eng.dense(weights,x,cublas=True)
    add('cublas',cublas,cublas.out,1,1,ysize,0,kind='native')
    if args.joint:
        # The dense oracle has precisely the same FP32 accumulation order.
        # It is run outside timing. All online work, including X, is captured.
        from joint import dense_reference
        bank=packed['joint']
        oracles={}
        def compare(name,c,size,group):
            if c.parts not in oracles:
                oracles[c.parts]=dense_reference(eng,weights,x,c.parts)()
            add(name,c,c.out,group,c.parts,size,c.scratch,ref=oracles[c.parts],u=c.unroll)
            entries[-1]['record'].update(base=None if name=='direct12' else 'r12',
                                         block=True,prefetch=True,seed=args.seed,
                                         tile_n=c.p.tile_n if name=='joint' else 16)
        entries[0]['record']['seed']=args.seed
        compare('joint',bank.prepare_decode(x,ids=ids),bank.size,len(ids))
        if args.controls:
            active=packed['u8s'].select([i-1 for i in ids])
            def separate(schedule):
                if d==4096:
                    return active.prepare_decode(x,schedule=schedule)
                # The old bandwidth.so covers D=4096. Use width.so for Down.
                shared=schedule=='shared'
                return active.linear(x,len(ids) if shared else 1,4,unroll=2 if shared else 4,
                                     block=True,pack_x=True,prefetch=True)
            compare('shared',separate('shared'),active.size,len(ids))
            if 0 not in ids:
                compare('individual',separate('individual'),active.size,1)
            direct=packed['direct12'].select([i-1 for i in ids])
            compare('direct12',direct.prepare_decode(x),direct.size,1)
        return entries
    if zipped:
        from zip_baseline import Projection
        zw=[zipped[i].clone() if r else zipped[i] for i,r in zip(ids,repeated)]
        for s in args.zip_splits:
            z=Projection(zw,x,s)
            add('zip',z,z.out,1,s,sum(a.size for a in zw),z.scratch,
                kind='pad8' if any(m<8 for m in rows) else 'bitmap')
    oracles={}
    if controls:
        # Keep the exact same U8S bytes for the original compressed-root kernel
        # and the dense-root control. Only the root storage/launch differs.
        for label,bank in [('bf16',controls['bf16']),('legacy',packed['u8s']),
                           ('independent',controls['independent'])]:
            active=bank.select([i-1 for i in ids])
            if not all(torch.equal(a.view(torch.int16),b.view(torch.int16))
                       for a,b in zip(active.restore(1,1),weights)):
                raise ValueError(f'{label} reference weight mismatch')
            g,s,u,prefetch=1,4,8 if max(rows)<=8 else 4,True
            if 0 in ids and label!='independent':
                u,prefetch=0,False
                if (label=='bf16' and ids[0]==0 and len(ids) in (1,2,4,5)
                        and max(rows)<=8 and d%128==0):
                    g,u=len(ids),2
            elif label=='legacy':
                g,s,u,prefetch=(2 if len(ids)%2==0 else 1),8,2,False
            if s not in oracles:
                oracles[s]=eng.dense(weights,x,1,s)()
            f=active.linear(x,g,s,unroll=u,pack_x=bool(u),block=bool(u),prefetch=prefetch)
            add(active.method,f,f.out,g,s,active.size,f.scratch,ref=oracles[s],kind=label,u=u)
            entries[-1]['record'].update(base={'bf16':'bf16','legacy':'r12','independent':None}[label],
                                          prefetch=prefetch)
    for method,all_w in packed.items():
        before=len(entries)
        active=all_w.select([i-1 for i in ids])
        for j,r in enumerate(repeated):
            if r and active.streams[j] is not None:
                active.streams[j]=active.streams[j].clone()
        for g in args.groups:
            if len(ids)%g:
                continue
            for s in args.splits:
                if d%((256 if method in ('ans','ans1','ans2','ans4','ans8','ans8r') else 16)*s):
                    continue
                trials=plans(method,ids,rows,d,s,g,args.unrolls,args.block,args.pack_x,active.root_code,
                             args.tile_n,args.prefetch,args.wg)
                if not trials:
                    continue
                restored=active.restore(g if g<=4 else 1,s)
                for j,(actual,truth) in enumerate(zip(restored,weights)):
                    if not torch.equal(actual.view(torch.int16),truth.view(torch.int16)):
                        raise ValueError(f'{method} model {ids[j]} G={g} split={s}: BF16 mismatch')
                del actual,restored
                if s not in oracles:
                    oracles[s]=eng.dense(weights,x,1,s)()
                for u,block in trials:
                    f=active.linear(x,g,s,unroll=u,pack_x=args.pack_x,block=block,
                                    tile_n=args.tile_n,prefetch=args.prefetch,wg=args.wg)
                    add(method,f,f.out,g,s,active.size,f.scratch,ref=oracles[s],u=u)
        if before==len(entries):
            raise ValueError(f'No compatible plan for {selection}, {method}')
        if args.controls:
            staged=active.root_code==32 and args.prefetch
            if staged:
                if d%256:
                    raise ValueError('The matched per-model S4 U4 control requires D divisible by 256')
                s,u,block,pack=4,4,True,max(rows)>1
            else:
                s,u,block,pack=control_plan(method,ids,rows,d,active.root_code)
            separate=[active.select([j]).linear([a],1,s,unroll=u,block=block,pack_x=pack,
                                                  prefetch=staged)
                      for j,a in enumerate(x)]
            if s not in oracles:
                oracles[s]=eng.dense(weights,x,1,s)()
            add(method,lambda cmds=separate: [f() for f in cmds], [z.out[0] for z in separate],
                1,s,active.size,sum(f.scratch for f in separate),ref=oracles[s],kind='separate',u=u)
            entries[-1]['record'].update(block=block,pack_x=pack,prefetch=staged)
            g=max((i for i in args.groups if i<=4 and len(ids)%i==0),default=1)
            if staged:
                g,s=1,1
            unpack=active.unpack_command(g,s)
            hot=eng.dense(unpack.out,x,cublas=True)
            add(method,lambda u=unpack,h=hot: (u(),h()),hot.out,g,s,active.size,ysize,
                kind='materialize',extra=2*ysize)
    return entries


def run_case(args,eng,prepared,selection,out):
    grouped=[candidates(config,eng,*data,selection) for config,data in prepared]
    variants=len(grouped[0])
    if not all(len(group)==variants for group in grouped):
        raise ValueError('Inconsistent plans across layers')
    entries=[x for group in grouped for x in group]
    if args.counters:
        order=replay_order(len(grouped),variants,random.Random(args.seed))
        for i in order:
            entries[i]['fn']()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for i in order:
            entry=entries[i]
            r=entry['record']
            args.label+=1
            r['counter']=f'gs{args.label:06d}'
            with torch.cuda.nvtx.range(r['counter']):
                entry['fn']()
            out.write(json.dumps(r,allow_nan=False)+'\n')
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        out.flush()
        return
    time_graphs(entries,args.warmup,args.samples,args.seed,len(grouped))
    for group in grouped:
        report(group,out)
    os.fsync(out.fileno())


def report(entries,out):
    ref=entries[0]['record']['us']
    for ent in entries:
        r=ent['record']
        selection=r['case']
        r.update(summary(ref,r['us'],r['q_ref'],r['q']))
        print(f"{selection:13} {r['method']:8} {r['kind']:11} G{r['g']} S{r['split']:2} U{r['unroll']} "
              f"{r['p50_us']:8.2f} us {r['speedup']:.3f}x {r['tbps']:.3f} TB/s "
              f"eta={r['eta']:.3f} err={r['max_rel_l2']:.5f}",flush=True)
        out.write(json.dumps(r,allow_nan=False)+'\n')
    out.flush()


def main():
    args=bench_options()
    args.label=0
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    eng=Engine(args.build,args.order)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    names=list(MODELS[args.family])
    idx=json.loads(args.manifest.read_text())
    want=sorted({i for selection in args.cases for i in case(selection)[0]} | {0})
    src=Path(__file__).resolve().parent
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[p for p in src.iterdir() if p.suffix in ('.cu','.cuh','.cpp','.py','.hpp') or p.name=='Makefile']
    sources.extend(src.parent/'compression'/p for p in ('t2.hpp','codec.cpp','models.json'))
    meta=dict(argv=sys.argv,utc=time.strftime('%FT%TZ',time.gmtime()),torch=torch.__version__,
              cuda=torch.version.cuda,cublas=eng.lib.gs_blas_version(),gpu=torch.cuda.get_device_name(),
              sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
              gpu_status=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,clocks.sm,clocks.mem,utilization.gpu','--format=csv'],text=True),
              sources={p.name:digest(p) for p in sources},index=digest(args.manifest),
              binaries={p.name:digest(p) for p in args.build.glob('*.so')})
    prepared=[]
    for layer in LAYERS[args.family] if args.rotate else [args.layer]:
        config=copy.copy(args)
        config.layer=layer
        local=meta.setdefault('by_layer',{}).setdefault(layer,{}) if args.rotate else meta
        prepared.append((config,prepare_projection(config,eng,names,idx,want,local)))
    args.out.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    torch.cuda.synchronize()
    with args.out.open('w') as out, torch.cuda.stream(torch.cuda.Stream()):
        for selection in args.cases:
            run_case(args,eng,prepared,selection,out)
    print('Verified all requested outputs.',flush=True)


def prepare_projection(args,eng,names,idx,want,meta):
    print(torch.cuda.get_device_name(),args.family,args.layer,args.projection,flush=True)
    host={i:matrix(args.cache/names[i],idx[names[i]],args.layer,args.projection) for i in want}
    originals={i:bf16(a) for i,a in host.items()}
    packed={}
    zipped=None
    shared=None
    if args.root=='r12':
        shared=torch.from_numpy(eng.packer.pack('r12',host[0],None)).to('cuda')
    if args.root=='zip':
        from zip_baseline import prepare
        db,meta['zip_base']=prepare(args.build,host,originals,[0],args.workers)
        shared=db[0].compressed_root()
        del db
    for method in args.methods:
        begin=time.monotonic()
        if method=='zip':
            from zip_baseline import prepare
            ids=[i for i in want if i or any(0 in case(v)[0] for v in args.cases)]
            zipped,meta[method]=prepare(args.build,host,originals,ids,args.workers)
            meta[method]['pack_upload_verify_seconds']=time.monotonic()-begin
            print(method,meta[method],flush=True)
            continue
        # One device copy of the base per candidate. The harness keeps other
        # candidates and dense ground truth only for interleaved measurements.
        root=shared
        if root is None:
            kind={'direct12':'r12','a8':'anchor'}.get(method,'root')
            raw_root=eng.packer.pack(kind,host[0],None)
            root=torch.from_numpy(raw_root).to('cuda')
        def encode(i):
            if method=='direct12':
                return eng.packer.pack('r12',host[i],None)
            raw=eng.packer.pack(method,host[0],host[i])
            return np.pad(raw,(0,12)) if method=='c4' else raw
        streams=[None]*4
        with ThreadPoolExecutor(args.workers) as pool:
            for i,raw in zip(want[1:],pool.map(encode,want[1:])):
                streams[i-1]=torch.from_numpy(raw).to('cuda')
        w=Packed(eng,method,host[0].shape,root,streams,{'bf16':0,'zip':16,'r12':32}[args.root])
        if w.root_code or method=='a8':
            actual=w.select([-1]).restore(1,1)[0]
            if not torch.equal(actual.view(torch.int16),originals[0].view(torch.int16)):
                raise ValueError('Compressed root decode mismatch')
            del actual
        packed[method]=w
        meta[method]=dict(root=root.numel(),streams=w.sizes,pack_upload_seconds=time.monotonic()-begin)
        print(method,meta[method],flush=True)
    if args.joint:
        torch.cuda.synchronize()
        start=time.monotonic()
        bank=packed['joint']=packed['u8s'].joint()
        torch.cuda.synchronize()
        info=meta['joint']=dict(convert_seconds=time.monotonic()-start,resident=bank.size)
        if bank.size!=packed['u8s'].size:
            raise ValueError('Joint storage mismatch')
        for i,y in enumerate(bank.restore()):
            if not torch.equal(y.view(torch.int16),originals[i].view(torch.int16)):
                raise ValueError(f'Joint weight mismatch for slot {i}')
        info['exact_weights']=5
        if args.controls:
            start=time.monotonic()
            direct=packed['direct12']=eng.pack('direct12',host[0],[host[i] for i in range(1,5)])
            torch.cuda.synchronize()
            meta['direct12']=dict(root=direct.root.numel(),streams=direct.sizes,
                                  pack_upload_seconds=time.monotonic()-start)
            for i,y in enumerate(direct.select([-1,0,1,2,3]).restore(1,1)):
                if not torch.equal(y.view(torch.int16),originals[i].view(torch.int16)):
                    raise ValueError(f'Direct12 weight mismatch for slot {i}')
        else:
            del packed['u8s']
    controls=(matched_controls(eng,host,want,shared,packed['u8s'].streams,args.workers,meta)
              if args.matched else None)
    return host,originals,packed,zipped,controls


if __name__ == '__main__':
    main()
