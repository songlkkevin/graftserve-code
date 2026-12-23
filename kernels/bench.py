"""Time real checkpoint projections on one CUDA device with interleaved CUDA graphs."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import torch

from engine import Engine, bf16
from joint import dense_reference
from layers import matrix, MODELS, LAYERS
from suite import bench_options
from metrics import case, budget, summary, replay_order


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


def candidates(args, eng, originals, packed, selection):
    ids, rows = case(selection)
    names = list(MODELS[args.family])
    weights = [originals[i] for i in ids]
    n, d = weights[0].shape
    metadata = dict(case=selection, models=[names[i] for i in ids], synthetic=False, seed=args.seed,
                    family=args.family, layer=args.layer, projection=args.projection, n=n, d=d)
    gen = torch.Generator(device='cuda').manual_seed(args.seed)
    x = [torch.randn(m, d, device='cuda', dtype=torch.bfloat16, generator=gen) for m in rows]
    refs = [xi.float() @ wi.float().T for xi, wi in zip(x, weights)]
    dense_bytes = 2 * n * d * len(ids)
    qref = budget(n, d, rows, 0, [])[0]
    entries = []

    def add(method, cmd, size, group, parts, kind):
        cmd()
        rel, ab = check_output(cmd.out, refs)
        if kind == 'fused':
            oracle = dense_reference(eng, weights, x, parts)()
            for y, ref in zip(cmd.out, oracle):
                if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                    raise ValueError(f'{method} differs from the same-order dense reduction')
        graph = capture(cmd)
        graph.replay()
        check_output(cmd.out, refs)
        rec = dict(**metadata, method=method, kind=kind, g=group, split=parts,
                   tile_n=cmd.p.tile_n if method == 'joint' else 16,
                   resident=size, q=qref-dense_bytes+size, q_ref=qref, scratch=cmd.scratch,
                   max_rel_l2=rel, max_abs=ab, us=[])
        entries.append(dict(record=rec, graph=graph, fn=cmd))

    add('cublas', eng.dense(weights, x, cublas=True), dense_bytes, 1, 1, 'native')
    if args.joint:
        bank = packed['joint']
        joint = bank.prepare_decode(x, ids=ids)
        add('joint', joint, bank.size, len(ids), joint.parts, 'fused')
        if args.controls:
            active = packed['direct12'].select([i-1 for i in ids])
            direct = active.prepare_decode(x)
            add('direct12', direct, active.size, 1, direct.parts, 'fused')
    else:
        from zip_baseline import Projection
        zipped = [packed['zip'][i] for i in ids]
        for split in args.zip_splits:
            add('zip', Projection(zipped, x, split), sum(w.size for w in zipped), 1, split,
                'pad8' if any(m < 8 for m in rows) else 'bitmap')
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
        print(f"{selection:13} {r['method']:8} {r['kind']:11} G{r['g']} S{r['split']:2} "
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
    want = list(range(5)) if args.joint else sorted({i for c in args.cases for i in case(c)[0]})
    src=Path(__file__).resolve().parent
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[p for p in src.iterdir() if p.suffix in ('.cu','.cuh','.cpp','.py','.hpp') or p.name=='Makefile']
    sources.extend(src.parent/'compression'/p for p in ('benchmark.py','models.json'))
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


def prepare_projection(args, eng, names, idx, want, meta):
    print(torch.cuda.get_device_name(), args.family, args.layer, args.projection, flush=True)
    host = {i: matrix(args.cache/names[i], idx[names[i]], args.layer, args.projection) for i in want}
    originals = {i: bf16(a) for i, a in host.items()}
    start = time.monotonic()
    if not args.joint:
        from zip_baseline import prepare
        zipped, meta['zip'] = prepare(args.build, host, originals, want, args.workers)
        meta['zip']['pack_upload_verify_seconds'] = time.monotonic()-start
        return originals, {'zip': zipped}

    variants = [host[i] for i in range(1, 5)]
    streams = eng.pack('u8s', host[0], variants, r12=True)
    torch.cuda.synchronize()
    meta['u8s'] = dict(root=streams.root.numel(), streams=streams.sizes,
                       pack_upload_seconds=time.monotonic()-start)
    start = time.monotonic()
    bank = streams.joint()
    torch.cuda.synchronize()
    if bank.size != streams.size:
        raise ValueError('Joint storage mismatch')
    del streams
    packed = {'joint': bank}
    meta['joint'] = dict(convert_seconds=time.monotonic()-start, resident=bank.size)
    for i, y in enumerate(bank.restore()):
        if not torch.equal(y.view(torch.int16), originals[i].view(torch.int16)):
            raise ValueError(f'Joint weight mismatch for slot {i}')
    meta['joint']['exact_weights'] = 5
    if args.controls:
        start = time.monotonic()
        direct = packed['direct12'] = eng.pack('direct12', host[0], variants)
        torch.cuda.synchronize()
        meta['direct12'] = dict(root=direct.root.numel(), streams=direct.sizes,
                                pack_upload_seconds=time.monotonic()-start)
        for i, y in enumerate(direct.select([-1, 0, 1, 2, 3]).restore(1, 1)):
            if not torch.equal(y.view(torch.int16), originals[i].view(torch.int16)):
                raise ValueError(f'Direct12 weight mismatch for slot {i}')
    return originals, packed


if __name__ == '__main__':
    main()
