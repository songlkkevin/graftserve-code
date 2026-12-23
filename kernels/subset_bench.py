"""Interleaved CUDA graphs for arbitrary base-plus-variant projections on H20."""
import hashlib
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

from bench import check_output, prepare_projection, time_graphs
from engine import Engine
from joint import dense_reference
from layers import LAYERS, MODELS
from metrics import budget, case, replay_order, summary
from subset_suite import STACK, options
from suite import bench_options


def commands(engine, dense, packed, ids, rows, gen, controls):
    bank = packed['joint']
    n, d = bank.shape
    weights = [dense[i] for i in ids]
    x = [torch.randn(m, d, device='cuda', dtype=torch.bfloat16, generator=gen) for m in rows]
    refs = [a.float() @ b.float().T for a, b in zip(x, weights)]
    qref, q = budget(n, d, rows, bank.sizes[0], [bank.sizes[i] for i in ids if i])
    batch = {'cublas': (engine.dense(weights, x, cublas=True), qref, 10*n*d),
             'subset': (bank.prepare_subset(x, ids=ids), q, bank.size)}
    if batch['subset'][0].weight_bytes + 2*sum(rows)*(n+d) != q:
        raise ValueError('Inconsistent selected stream lengths')
    if controls:
        keys = [i-1 for i in ids]
        direct = packed['direct12'].select(keys)
        selected = packed['u8s'].select(keys)
        if selected.size != batch['subset'][0].weight_bytes:
            raise ValueError('Separated and joint weights must have equal logical traffic')
        direct_bank = packed['direct12']
        batch['direct12'] = (direct.prepare_decode(x), direct.size+qref-2*len(ids)*n*d,
                             direct_bank.root.numel()+sum(direct_bank.sizes))
        legacy = selected.linear(x, len(ids), 4, unroll=2, block=True, pack_x=True, prefetch=True)
        batch['separated'] = (legacy, q, bank.size)
        if len(ids) == 5:
            batch['v8'] = (bank.prepare_decode(x, ids=ids), q, bank.size)
    oracles = {}
    for method, (cmd, byte_count, resident) in batch.items():
        cmd()
        rel, ab = check_output(cmd.out, refs)
        if method != 'cublas':
            if cmd.parts not in oracles:
                oracles[cmd.parts] = dense_reference(engine, weights, x, cmd.parts)()
            for a, b in zip(cmd.out, oracles[cmd.parts]):
                if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                    raise ValueError(('MMA output mismatch', method, ids, rows, n, d))
        route = 'v8' if getattr(cmd, 'use_joint', False) else method
        yield method, cmd, dict(n=n, d=d, q_ref=qref, q=byte_count, resident=resident, route=route,
                                scratch=cmd.scratch, parts=cmd.parts, tile=cmd.p.tile_n,
                                max_rel_l2=rel, max_abs=ab)


def capture_batch(batch):
    # All commands own their inputs, outputs and workspaces. Capture occurs
    # on a dedicated non-default stream after initializing every library.
    def run():
        for cmd in batch:
            cmd()

    run()
    expected = [y.clone() for cmd in batch for y in cmd.out]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    run()
    graph.capture_end()
    for cmd in batch:
        for y in cmd.out:
            y.fill_(float('nan'))
    graph.replay()
    if any(not torch.equal(a.view(torch.int16), b.view(torch.int16))
           for a, b in zip(expected, (y for cmd in batch for y in cmd.out))):
        raise ValueError('CUDA graph replay did not reproduce all outputs')
    return run, graph


def entries_for_layer(opt, engine, family, layer, panels, request, seed):
    ids, rows = case(request)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    batches = {}
    for proj, (dense, packed) in panels.items():
        for method, cmd, details in commands(engine, dense, packed, ids, rows, rng, opt.controls):
            batches.setdefault(method, []).append((cmd, dict(details, projection=proj)))
    for method, batch in batches.items():
        run, graph = capture_batch([cmd for cmd, _ in batch])
        details = [r for _, r in batch]
        totals = {f: sum(r[f] for r in details) for f in ('q', 'q_ref', 'resident', 'scratch')}
        rec = dict(family=family, layer=layer, projection='stack' if opt.stack else next(iter(panels)),
                   case=request, k=len(ids), seed=seed, method=method, panels=details, **totals, us=[])
        yield dict(fn=run, graph=graph, record=rec)


def measure(opt, engine, family, bundle, request, seed, out):
    entries = [e for layer, panels in bundle.items()
               for e in entries_for_layer(opt, engine, family, layer, panels, request, seed)]
    layers = len(bundle)
    methods = len(entries)//layers
    if opt.counters:
        order = replay_order(layers, methods, random.Random(seed))
        for i in order:
            entries[i]['fn']()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for i in order:
            opt.label += 1
            entry = entries[i]
            rec = entry['record']
            rec['counter'] = f'gs{opt.label:06d}'
            with torch.cuda.nvtx.range(rec['counter']):
                entry['fn']()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        time_graphs(entries, opt.warmup, opt.samples, seed, layers)
        for i in range(0, len(entries), methods):
            ref = entries[i]['record']['us']
            for entry in entries[i:i+methods]:
                rec = entry['record']
                rec.update(summary(ref, rec['us'], rec['q_ref'], rec['q']))
    for entry in entries:
        out.write(json.dumps(entry['record'], allow_nan=False)+'\n')
    out.flush()
    return [e['record']['eta'] for e in entries if not opt.counters and e['record']['method']=='subset']


def prepare(opt, engine, family, projections, idx, meta):
    bundle = {}
    for layer in LAYERS[family] if opt.rotate else LAYERS[family][:1]:
        panels = bundle[layer] = {}
        for proj in projections:
            args = bench_options(['--joint', '--order', '1', '--methods', 'u8s', '--root', 'r12',
                                  '--family', family, '--projection', proj, '--layer', str(layer)])
            args.build, args.manifest, args.cache = opt.build, opt.manifest, opt.cache
            args.controls, args.cases = opt.controls, opt.cases
            info = dict(family=family, layer=layer, projection=proj)
            _, dense, packed, _, _ = prepare_projection(args, engine, list(MODELS[family]), idx,
                                                       list(range(5)), info)
            panels[proj] = (dense, packed)
            meta['panels'].append(info)
    return bundle


def main():
    opt = options()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    eng = Engine(opt.build, 1)
    idx = json.loads(opt.manifest.read_text())
    src = Path(__file__).resolve().parent
    files = [opt.manifest, *opt.build.glob('*.so'), src.parent/'compression/codec.cpp',
             src.parent/'compression/t2.hpp',
             *(p for p in src.iterdir() if p.suffix in ('.py', '.cu', '.cuh', '.cpp', '.hpp') or p.name == 'Makefile')]
    meta = dict(command=sys.argv, cases=opt.cases, seeds=opt.seeds,
                utc=time.strftime('%FT%TZ', time.gmtime()), torch=torch.__version__,
                cuda=torch.version.cuda, cublas=eng.lib.gs_blas_version(),
                gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_properties(eng.device).multi_processor_count,
                nvcc=subprocess.check_output(['nvcc', '--version'], text=True),
                files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}, panels=[])
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    sidecar = opt.out.with_suffix('.meta.json')
    # An Nsight application replay restarts the process once per pass.
    # Only reuse metadata generated by this exact profiling invocation.
    mode = 'x'
    if opt.app_replay and opt.out.exists():
        previous = json.loads(sidecar.read_text())
        if any(previous[k] != meta[k] for k in ('command', 'files', 'seeds', 'cases')):
            raise ValueError('Refusing to overwrite a different profiling run')
        mode = 'w'
    with opt.out.open(mode) as out:
        for family in opt.families:
            for block in [STACK] if opt.stack else [(p,) for p in opt.projections]:
                bundle = prepare(opt, eng, family, block, idx, meta)
                sidecar.write_text(json.dumps(meta, indent=2))
                torch.cuda.synchronize()
                with torch.cuda.stream(torch.cuda.Stream()):
                    for k, requests in itertools.groupby(opt.cases, key=lambda s: len(case(s)[0])):
                        grid = list(requests)
                        for seed in opt.seeds:
                            rates = []
                            for request in grid:
                                rates.extend(measure(opt, eng, family, bundle, request, seed, out))
                            if rates:
                                print(f'{family} {block} K={k} seed={seed} '
                                      f'{sum(t >= .95 for t in rates)}/{len(rates)} min={min(rates):.3%}',
                                      flush=True)
                            else:
                                print(f'{family} {block} K={k} profiled {len(grid)*len(bundle)} cases',
                                      flush=True)
                torch.cuda.synchronize()
                del bundle
                torch.cuda.empty_cache()
    meta['end_utc'] = time.strftime('%FT%TZ', time.gmtime())
    meta['peak_allocated'] = torch.cuda.max_memory_allocated()
    sidecar.write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
