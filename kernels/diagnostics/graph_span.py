"""Measure the same three projections under different CUDA Graph boundaries.

Set PYTHONPATH to kernels. This is a launch diagnostic, separate from the
single-projection acceptance grid. Each layer owns its own real weights.
"""
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time

from layers import LAYERS
from metrics import case, summary
from r12_report import write
from subset_suite import options

MODES = ('individual', 'sequence', 'combined')
METHODS = ('cublas', 'subset')


def measure(engine, bundle, proj, request, seed, opt):
    import torch
    from subset_bench import capture_batch, commands

    ids, rows = case(request)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    batches = {m: [] for m in METHODS}
    sizes = {}
    for panels in bundle.values():
        dense, packed = panels[proj]
        for m, cmd, panel in commands(engine, dense, packed, ids, rows, rng, False):
            batches[m].append(cmd)
            sizes.setdefault(m, []).append(panel['q'])
    graphs = {}
    for m, cmds in batches.items():
        single = [capture_batch([cmd])[1] for cmd in cmds]
        graphs['individual', m] = [[g] for g in single]
        graphs['sequence', m] = [single]
        graphs['combined', m] = [[capture_batch(cmds)[1]]]

    # Keep operands, order (middle, first, last), output addresses and
    # number of projections identical. Alternate all six schedules.
    order = list(graphs)
    shuffle = random.Random(seed)
    events = {key: [] for key in order}
    for i in range(-opt.warmup, opt.samples):
        shuffle.shuffle(order)
        if i == 0:
            torch.cuda.synchronize()
        for key in order:
            intervals = []
            for launches in graphs[key]:
                if i >= 0:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                for graph in launches:
                    graph.replay()
                if i >= 0:
                    end.record()
                    intervals.append((start, end))
            if i >= 0:
                events[key].append(intervals)
    torch.cuda.synchronize()
    for (mode, method), series in events.items():
        raw = [[round(a.elapsed_time(b)*1000, 4) for a, b in run] for run in series]
        yield dict(mode=mode, method=method, seed=seed, case=request, projection=proj,
                   layers=list(bundle), layer_bytes=sizes[method], intervals_us=raw)


def bench():
    import torch
    from engine import Engine
    from subset_bench import prepare

    opt = options()
    if not opt.rotate or opt.stack or opt.controls or opt.counters:
        raise ValueError('Use --rotate and individual projections with two methods')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    engine = Engine(opt.build, 1)
    index = json.loads(opt.manifest.read_text())
    files = [Path(__file__), opt.manifest, *opt.build.glob('*.so')]
    meta = dict(command=sys.argv, panels=[], utc=time.strftime('%FT%TZ', time.gmtime()),
                files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    opt.out.parent.mkdir(exist_ok=True, parents=True)
    with opt.out.open('x') as out:
        for family, proj in itertools.product(opt.families, opt.projections):
            bundle = prepare(opt, engine, family, [proj], index, meta)
            torch.cuda.synchronize()
            with torch.cuda.stream(torch.cuda.Stream()):
                for seed, request in itertools.product(opt.seeds, opt.cases):
                    for r in measure(engine, bundle, proj, request, seed, opt):
                        out.write(json.dumps(dict(family=family, **r), allow_nan=False)+'\n')
                    out.flush()
            torch.cuda.synchronize()
            del bundle
            torch.cuda.empty_cache()
            print(f'{family} {proj} complete', flush=True)
    meta['end_utc'] = time.strftime('%FT%TZ', time.gmtime())
    opt.out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2))


def report(path, reference):
    from joint_report import check_sizes, reference_data
    from metrics import budget
    from layers import expected_shapes, projection_shape

    meta = json.loads(path.with_suffix('.meta.json').read_text())
    opt = options(meta['command'][1:])
    sources = reference_data(reference)
    if ('end_utc' not in meta or meta['files'][opt.manifest.name] != sources[0]
            or meta['files'][Path(__file__).name] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
        raise ValueError('Wrong manifest, script or incomplete measurement')
    panels = {}
    for panel in meta['panels']:
        key = panel['family'], panel['layer'], panel['projection']
        if key in panels or panel['joint']['exact_weights'] != 5:
            raise ValueError('Unexpected repacking or missing verification')
        check_sizes(sources, panel, *key, False)
        panels[key] = panel
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = tuple(row[k] for k in ('family', 'projection', 'case', 'seed', 'mode', 'method'))
        if key in records:
            raise ValueError('Repeated diagnostic record')
        records[key] = row
    for fam, proj, req, seed in itertools.product(opt.families, opt.projections, opt.cases, opt.seeds):
        ids, rows = case(req)
        expected = []
        for layer in LAYERS[fam]:
            n, d = projection_shape(expected_shapes(fam), layer, proj)
            sizes = panels[fam, layer, proj]['u8s']
            lengths = [sizes['root'], *sizes['streams']]
            expected.append(budget(n, d, rows, 0, [lengths[i] for i in ids]))
        q_ref, q = map(sum, zip(*expected))
        for mode in MODES:
            events = {}
            for i, m in enumerate(METHODS):
                r = records.pop((fam, proj, req, seed, mode, m))
                values = r['intervals_us']
                count = len(expected) if mode == 'individual' else 1
                if (r['layers'] != LAYERS[fam] or r['layer_bytes'] != [b[i] for b in expected]
                        or len(values) != opt.samples or any(len(t) != count or
                            any(not 0 < x < float('inf') for x in t) for t in values)):
                    raise ValueError('Non-comparable diagnostic schedules')
                events[m] = [sum(t) for t in values]
            yield dict(family=fam, projection=proj, case=req, seed=seed, mode=mode,
                       layers=' '.join(map(str, LAYERS[fam])), samples=opt.samples,
                       q_ref=q_ref, q=q, **summary(events['cublas'], events['subset'], q_ref, q))
    if records:
        raise ValueError('Extra diagnostics')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--report']:
        raw, ref, dest = map(Path, sys.argv[2:])
        write(dest, report(raw, ref))
    else:
        bench()
