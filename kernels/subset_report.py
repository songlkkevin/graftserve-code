"""Audit the selective Decode grid against raw events, NVTX counters and CPU stream sizes."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

from counters import aggregate
from joint_report import check_sizes, hardware_rates, reference_data, METRICS, HARDWARE
from layers import LAYERS, expected_shapes, projection_shape
from metrics import budget, case, summary
from r12_report import write
from subset_suite import STACK, options

KEY = ('family', 'layer', 'projection', 'case', 'k')
FIXED = ('q_ref', 'q', 'resident', 'scratch', 'parts', 'tile', 'route')


def fingerprints(meta):
    """Compare the runtime, libraries and sources used to collect the data."""
    files = {Path(k).name: v for k, v in meta['files'].items()}
    if len(files) != len(meta['files']) or any(len(v) != 64 for v in files.values()):
        raise ValueError('Ambiguous file names or incomplete hashes')
    required = {'subset.so', 'joint.so', 'pack.so', 'decode.so', 'width.so', 'bandwidth.so',
                'subset.cu', 'joint.cu', 'joint_codec.cuh', 'stripe.cuh', 'codec.cpp', 't2.hpp',
                'subset.py', 'subset_bench.py', 'subset_suite.py', 'joint.py', 'bench.py', 'engine.py'}
    if not required <= files.keys():
        raise ValueError('Missing library or source fingerprints')
    runtime = {k: meta[k] for k in ('gpu', 'sm', 'torch', 'cuda', 'cublas', 'nvcc')}
    key = json.dumps([runtime, files], sort_keys=True).encode()
    return hashlib.sha256(key).hexdigest()


def validate_panel(panel, method, meta, ids, rows):
    name = panel['projection']
    n, d = projection_shape(expected_shapes(meta['family']), meta['layer'], name)
    if (n, d) != (panel['n'], panel['d']):
        raise ValueError('Unexpected projection dimensions')
    bank = meta['direct12' if method == 'direct12' else 'u8s']
    sizes = [bank['root'], *bank['streams']]
    dense = method == 'cublas'
    route = panel['route']
    if route == 'v8' and len(ids) != 5:
        raise ValueError('All five slots are required for the v8 path')
    if route != method and (method, route) != ('subset', 'v8'):
        raise ValueError('Mislabeled operator route')
    qref, q = budget(n, d, rows, 0, [sizes[i] for i in ids])
    resident = 10*n*d if dense else sum(sizes)
    if (panel['q_ref'], panel['q'], panel['resident']) != (qref, qref if dense else q, resident):
        raise ValueError('Traffic includes missing, repeated or inactive weights')
    if (not 0 <= panel['max_rel_l2'] <= .004 or not 0 <= panel['max_abs'] < math.inf
            or panel['parts'] < 1 or panel['tile'] % 16 or panel['tile'] < 16):
        raise ValueError('Invalid plan or error measurement')
    height = 1 << (max(rows)-1).bit_length()
    if dense:
        allowed = (0,)
    elif method in ('direct12', 'separated'):
        allowed = (0 if height == 1 else 2*len(ids)*d*8,)
    else:
        allowed = (0, 2*len(ids)*d*height)
    if panel['scratch'] not in allowed:
        raise ValueError('Unexpected activation workspace')


def validate_times(record, ref, samples):
    times = record['us']
    if len(times) != samples or not all(0 < v < math.inf for v in times):
        raise ValueError('Incomplete or invalid event series')
    values = summary(ref, times, record['q_ref'], record['q'])
    if not all(math.isclose(record[k], v, rel_tol=1e-9) for k, v in values.items()):
        raise ValueError('Stored metrics disagree with raw CUDA events')


def load(path, reference):
    meta = json.loads(path.with_suffix('.meta.json').read_text())
    opt = options(meta['command'][1:])
    if (opt.cases != meta['cases'] or opt.seeds != meta['seeds'] or 'end_utc' not in meta
            or meta['files'][str(opt.manifest)] != reference[0]):
        raise ValueError(f'Incomplete run or different checkpoint manifest at {path}')
    panels = {}
    for panel in meta['panels']:
        key = panel['family'], panel['layer'], panel['projection']
        if key in panels:
            raise ValueError('Panel was packed more than once in this run')
        check_sizes(reference, panel, *key, opt.controls)
        if (panel['joint']['exact_weights'] != 5
                or panel['joint']['resident'] != panel['u8s']['root'] + sum(panel['u8s']['streams'])):
            raise ValueError('Resident bank count or weight verification mismatch')
        panels[key] = panel
    expected = {(family, layer, name) for family in opt.families
                for layer in (LAYERS[family] if opt.rotate else LAYERS[family][:1])
                for name in (STACK if opt.stack else opt.projections)}
    if set(panels) != expected:
        raise ValueError('Incomplete or extra packed panels')
    records = list(map(json.loads, path.read_text().splitlines()))
    if opt.counters:
        with path.with_suffix('.csv').open() as raw:
            records = aggregate(records, raw, include_duration=True)
    groups = defaultdict(dict)
    for r in records:
        key = (r['seed'], r['family'], r['layer'], r['projection'], r['case'])
        if r['method'] in groups[key]:
            raise ValueError('Duplicated method within a comparison')
        groups[key][r['method']] = r
    for family in opt.families:
        layers = LAYERS[family] if opt.rotate else LAYERS[family][:1]
        names = ['stack'] if opt.stack else opt.projections
        for seed, layer, proj, request in itertools.product(opt.seeds, layers, names, opt.cases):
            key = (seed, family, layer, proj, request)
            group = groups.pop(key, {})
            ids, rows = case(request)
            methods = {'cublas', 'subset'}
            if opt.controls:
                methods.update(('direct12', 'separated'))
                if len(ids) == 5:
                    methods.add('v8')
            if set(group) != methods:
                raise ValueError(f'Incomplete or extra methods in {key}')
            for method, r in group.items():
                if r['k'] != len(ids) or [p['projection'] for p in r['panels']] != (list(STACK) if opt.stack else [proj]):
                    raise ValueError(f'Wrong number or order of projections for {key}')
                for p in r['panels']:
                    validate_panel(p, method, panels[family, layer, p['projection']], ids, rows)
                for field in ('q', 'q_ref', 'resident', 'scratch'):
                    if r[field] != sum(p[field] for p in r['panels']):
                        raise ValueError(f'{field} does not cover the full command')
                for field in ('parts', 'tile', 'route'):
                    r[field] = ' '.join(str(p[field]) for p in r['panels'])
                for field in ('max_rel_l2', 'max_abs'):
                    r[field] = max(p[field] for p in r['panels'])
                if opt.counters:
                    if method in ('subset', 'v8') and r['kernels'] != sum(1+bool(p['scratch']) for p in r['panels']):
                        raise ValueError('Unexpected number of subset kernels')
                    if method == 'cublas' and r['kernels'] != len(ids)*len(r['panels'])+r['reductions']:
                        raise ValueError('Incomplete cuBLAS kernel group')
                else:
                    validate_times(r, group['cublas']['us'], opt.samples)
            if opt.counters:
                hardware_rates(list(group.values()))
            yield group
    if groups:
        raise ValueError('Unrequested cases in raw records')


def summarize(runs):
    ref = runs[0]
    seeds = sorted(r['seed'] for r in runs)
    if len(seeds) != len(set(seeds)) or any(
            len(r['us']) != len(ref['us']) or any(r[k]!=ref[k] for k in KEY+FIXED+('method',)) for r in runs):
        raise ValueError('Repeated seed or inconsistent dispatch in the same series')
    data = {k:ref[k] for k in KEY+('method',)+FIXED}
    data.update(samples=len(ref['us']), runs=len(runs), seeds=' '.join(map(str,seeds)),
                max_rel_l2=max(r['max_rel_l2'] for r in runs), max_abs=max(r['max_abs'] for r in runs))
    if ref['us']:
        data.update({k:median(r[k] for r in runs) for k in METRICS})
        data.update(limit_us=data['goal_us']/.95, worst_eta=min(r['eta'] for r in runs),
                    meets_95=sum(r['eta']>=.95 for r in runs), faster=sum(r['speedup']>1 for r in runs))
    else:
        data.update({k:median(r[k] for r in runs) for k in HARDWARE})
    return data


def audit(sources, reference):
    series, coverage = defaultdict(list), {}
    jobs, build = [], None
    for label, path in sources:
        meta = json.loads(path.with_suffix('.meta.json').read_text())
        digest = fingerprints(meta)
        if build is None:
            build = digest
        if digest != build:
            raise ValueError('Different build, source, or CUDA runtime in the same report')
        opt = options(meta['command'][1:])
        count = 0
        for group in load(path, reference):
            count += 1
            for r in group.values():
                series[(label, *(r[k] for k in KEY), r['method'])].append(r)
        jobs.append(dict(series=label, job=path.parent.name, comparisons=count, utc=meta['utc'],
                         end_utc=meta['end_utc'], gpu=meta['gpu'], sm=meta['sm'], cuda=meta['cuda'],
                         torch=meta['torch'], cublas=meta['cublas'], peak_allocated=meta['peak_allocated'],
                         raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         counter_sha256=(hashlib.sha256(path.with_suffix('.csv').read_bytes()).hexdigest()
                                         if opt.counters else ''),
                         build_sha256=build, subset_sha256=meta['files'][str(opt.build/'subset.so')],
                         command=' '.join(meta['command'])))
    timings, counters, by_seed, cases = [], [], defaultdict(list), []
    for key, runs in sorted(series.items()):
        row = dict(series=key[0], **summarize(runs))
        config = (row['samples'], row['seeds'])
        if coverage.setdefault(key[0], config) != config:
            raise ValueError('Mismatched samples or seeds within a series')
        if row['samples']:
            timings.append(row)
            if row['method']=='subset':
                for r in sorted(runs, key=lambda entry: entry['seed']):
                    by_seed[key[0],r['k'],r['family'],r['projection'],r['seed']].append(r)
                    cases.append(dict(series=key[0], **{f:r[f] for f in KEY+('seed', 'ref_us', 'p50_us',
                                      'p95_us', 'speedup', 'eta')}, meets_95=int(r['eta']>=.95)))
        else:
            counters.append(row)
    counts = []
    for (label,k,fam,proj,seed), rs in sorted(by_seed.items()):
        low = min(rs, key=lambda r:r['eta'])
        counts.append(dict(series=label,k=k,family=fam,projection=proj,seed=seed,cases=len(rs),
                           meets_95=sum(r['eta']>=.95 for r in rs),faster=sum(r['speedup']>1 for r in rs),
                           eta_min=low['eta'],eta_median=median(r['eta'] for r in rs),
                           slowest_layer=low['layer'],slowest_case=low['case'],
                           speedup_min=min(r['speedup'] for r in rs),speedup_median=median(r['speedup'] for r in rs)))
    return {'jobs':jobs, 'timings':timings, 'traffic':counters, 'seeds':counts, 'cases':cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='CPU-verified results/decode directory')
    parser.add_argument('runs', nargs='+', help='SERIES=raw/job/results.jsonl, grouped by series')
    args = parser.parse_args()
    sources = [(name, Path(path)) for name, path in (r.split('=', 1) for r in args.runs)]
    tables = audit(sources, reference_data(args.reference))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            write(args.out/(name+'.csv'),rows)
            print(name, len(rows))


if __name__ == '__main__':
    main()
