"""Compare the same prepared commands in eager and CUDA Graph mode.

Keep each projection's inputs, outputs, workspace and compiled kernels fixed.
In each pair both methods use the same launch mode. Alternate methods so a
second replay of the same weight representation never immediately follows it.
"""
import itertools
import json
from pathlib import Path
import random
import sys
import time

from benchmarks.layers import LAYERS
from benchmarks.metrics import case, summary
from benchmarks.report_common import check_sizes, checked_files, digest, reference_data, source_hashes, write
from benchmarks.subset_report import validate_panel
from benchmarks.subset_suite import options

MODES = ('eager', 'graph')
METHODS = ('cublas', 'subset')


def schedule(seed, count):
    rng = random.Random(seed)
    methods = METHODS if seed % 2 else METHODS[::-1]
    for _ in range(count):
        for mode in (MODES if rng.randrange(2) else MODES[::-1]):
            for method in methods:
                yield mode, method


def measure(opt, engine, panel, req, seed, events):
    import torch
    from benchmarks.subset_bench import capture_batch, commands

    ids, rows = case(req)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    inputs = list(commands(engine, *panel, ids, rows, rng, False))
    cmd = {m: c for m, c, _ in inputs}
    graphs = {m: capture_batch([c])[1] for m, c in cmd.items()}
    launch = {('eager', m): c for m, c in cmd.items()}
    launch.update({('graph', m): g.replay for m, g in graphs.items()})
    expected = {m: [y.clone() for y in c.out] for m, c in cmd.items()}
    for key, run in launch.items():
        m = key[1]
        for y in cmd[m].out:
            y.fill_(float('nan'))
        run()
        for a, b in zip(cmd[m].out, expected[m]):
            if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                raise ValueError(('Launch changed output', key, req, seed))

    order = list(schedule(seed, opt.warmup + opt.samples))
    for key in order[:4*opt.warmup]:
        launch[key]()
    torch.cuda.synchronize()
    timed = order[4*opt.warmup:]
    for key, (begin, end) in zip(timed, events):
        begin.record()
        launch[key]()
        end.record()
    torch.cuda.synchronize()
    times = {mode: {m: [] for m in METHODS} for mode in MODES}
    for (mode, method), (begin, end) in zip(timed, events):
        times[mode][method].append(round(begin.elapsed_time(end)*1000, 4))
    return dict(case=req, seed=seed, us=times, plans={m: p for m, _, p in inputs})


def bench():
    import torch
    from decode.dispatch import Engine
    from benchmarks.subset_bench import prepare

    opt = options()
    if opt.rotate or opt.stack or opt.controls or opt.counters:
        raise ValueError('Use middle layers with one projection and two methods at a time')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    engine = Engine(opt.build, 1)
    index = json.loads(opt.manifest.read_text())
    files = source_hashes()
    files.update({p.name: digest(p) for p in [opt.manifest, *opt.build.glob('*.so')]})
    meta = dict(command=sys.argv, panels=[], utc=time.strftime('%FT%TZ', time.gmtime()),
                files=files)
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Force lazy creation of the event pool outside the timed interval.
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(4*opt.samples)]
        for a, b in events:
            a.record()
            b.record()
    with opt.out.open('x') as out:
        for family, proj in itertools.product(opt.families, opt.projections):
            layer = LAYERS[family][0]
            bundle = prepare(opt, engine, family, [proj], index, meta)
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                for seed, req in itertools.product(opt.seeds, opt.cases):
                    r = measure(opt, engine, bundle[layer][proj], req, seed, events)
                    r.update(family=family, layer=layer, projection=proj)
                    out.write(json.dumps(r, allow_nan=False)+'\n')
            torch.cuda.synchronize()
            del bundle
            torch.cuda.empty_cache()
            out.flush()
            print(f'{family} {proj} both modes complete', flush=True)
    meta['end_utc'] = time.strftime('%FT%TZ', time.gmtime())
    opt.out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2))


def report(reference, paths):
    ref = reference_data(reference)
    config, seen = None, set()
    for path in paths:
        meta = json.loads(path.with_suffix('.meta.json').read_text())
        opt = options(meta['command'][1:])
        files = meta['files']
        if 'benchmarks/launch_modes.py' in files:
            checked_files(files, subset=True)
            script_ok = files['benchmarks/launch_modes.py'] == digest(Path(__file__))
        else:
            # Historical launch-mode runs stored only the script, binaries and manifest.
            script_ok = files.get('launch_modes.py') in {
                'b72aa03128a8a7c7b80d903db2c1c991ff8b1f6e6c5323da56b454f4fdf35b18',  # 20f335e
                'd32419f5f4b0440681ce0edea9b5d3d32230b4876138c262d65b1113409c0ee0',  # 69b1275
            }
        if 'end_utc' not in meta or files.get(opt.manifest.name) != ref[0] or not script_ok:
            raise ValueError('Wrong manifest, script or incomplete measurement')
        current = (meta['files'], opt.samples, opt.seeds, opt.cases, opt.warmup, opt.projections)
        if config is not None and config != current:
            raise ValueError('Different launch measurement settings or builds')
        config = current
        panels = {}
        for p in meta['panels']:
            key = p['family'], p['layer'], p['projection']
            if key in panels or key in seen or p['joint']['exact_weights'] != 5:
                raise ValueError('Unexpected repacking or missing weight verification')
            check_sizes(ref, p, *key, False)
            panels[key] = p
        expected = {(f, LAYERS[f][0], g) for f in opt.families for g in opt.projections}
        if set(panels) != expected:
            raise ValueError('Wrong panel coverage')
        seen.update(expected)
        todo = set(itertools.product(expected, opt.cases, opt.seeds))
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = r['family'], r['layer'], r['projection']
            todo.remove((key, r['case'], r['seed']))
            ids, rows = case(r['case'])
            if set(r['plans']) != set(METHODS) or set(r['us']) != set(MODES):
                raise ValueError('Incomplete launch pair')
            for m, plan in r['plans'].items():
                validate_panel(dict(plan, projection=r['projection']), m, panels[key], ids, rows)
            p = r['plans']['subset']
            for mode, events in r['us'].items():
                if set(events) != set(METHODS) or any(
                        len(t) != opt.samples or any(not 0 < v < float('inf') for v in t)
                        for t in events.values()):
                    raise ValueError('Incomplete or nonpositive CUDA events')
                yield dict(family=key[0], layer=key[1], projection=key[2], case=r['case'],
                           k=len(ids), seed=r['seed'], mode=mode, samples=opt.samples,
                           q_ref=p['q_ref'], q=p['q'], route=p['route'], scratch=p['scratch'],
                           **summary(events['cublas'], events['subset'], p['q_ref'], p['q']))
        if todo:
            raise ValueError('Missing launch pairs')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--report']:
        source, output, *runs = map(Path, sys.argv[2:])
        if not runs:
            raise ValueError('Expected one or more raw measurements')
        write(output, list(report(source, runs)))
    else:
        bench()
