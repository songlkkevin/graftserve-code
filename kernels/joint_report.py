"""Audit paired H20 CUDA events and separate NVTX counter runs from bench.py."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from counters import aggregate
from decode_report import check, COUNTS
from joint import layout, plan, tiling
from layers import LAYERS, MODELS, expected_shapes, projection_shape
from metrics import budget, case
from r12_report import table, write
from suite import bench_options


KEY = 'family layer projection case method'.split()
FIXED = 'n d g split tile_n resident scratch q q_ref'.split()
METRICS = 'ref_us p50_us p95_us speedup ref_tbps tbps goal_us eta'.split()
HARDWARE = COUNTS + ['reductions', 'profile_ns', 'dram_tbps', 'dram_ratio']


def hardware_rates(group):
    """Measured DRAM bytes per summed GPU kernel duration, separate from events."""
    for r in group:
        r['dram_tbps'] = (r['dram_read'] + r['dram_write']) / (1000 * r['profile_ns'])
    ref = next(r['dram_tbps'] for r in group if r['method'] == 'cublas')
    if not ref:
        raise ValueError('Expected measured cuBLAS DRAM traffic')
    for r in group:
        r['dram_ratio'] = r['dram_tbps'] / ref


def validate_group(group, meta, seed, samples, controls):
    first = group[0]
    ids, rows = case(first['case'])
    n, d = first['n'], first['d']
    if (n, d) != projection_shape(expected_shapes(first['family']), first['layer'], first['projection']):
        raise ValueError('Dimensions differ from the checkpoint manifest')
    h, parts, _ = plan(n, ids, rows, d)
    _, tile = tiling(n, len(ids), d, h)
    sizes = meta['u8s']
    layout(n, d, sizes['root'], sizes['streams'])
    size = sizes['root'] + sum(sizes['streams'])
    if meta['joint']['exact_weights'] != 5 or meta['joint']['resident'] != size:
        raise ValueError('Unverified weights or unexpected joint size')
    expected = {'cublas': n*d*2*len(ids), 'joint': size}
    if controls:
        direct = meta['direct12']
        expected['direct12'] = sum([direct['root'], *direct['streams']][i] for i in ids)
        expected['shared'] = size
        if 0 not in ids:
            expected['individual'] = size
    by_method = {r['method']: r for r in group}
    if len(group) != len(expected) or by_method.keys() != expected.keys():
        raise ValueError('Missing or duplicate paired measurement')
    new = by_method['joint']
    scratch = 0 if tile != 16 else h*d*2*len(ids)
    if (new['scratch'], new['g'], new['split'], new['tile_n']) != (
            scratch, len(ids), parts, tile):
        raise ValueError('Unexpected launch plan or scratch allocation')
    for method, r in by_method.items():
        if (any(r[k] != first[k] for k in KEY[:-1] + ['n', 'd'])
                or r['seed'] != seed or r['synthetic'] or r['resident'] != expected[method]
                or (r['q_ref'], r['q']) != budget(n, d, rows, expected[method], [])
                or len(r['us']) != samples or not 0 <= r['max_rel_l2'] <= .004
                or not 0 <= r['max_abs'] < math.inf):
            raise ValueError(f'Invalid {method} observation for {first["case"]}')
        if samples:
            check(r, by_method['cublas']['us'])
        elif method == 'joint' and r['kernels'] != (1 if tile != 16 else 2):
            raise ValueError('Expected a single projection or input packing plus projection')
        elif method == 'cublas':
            reductions = r.get('reductions', 0)
            if reductions not in (0, len(ids)) or r['kernels'] != len(ids) + reductions:
                raise ValueError('Expected one cuBLAS projection and any split-K reduction per model')


def summarize(mode, runs):
    record = {k: runs[0][k] for k in KEY+FIXED}
    seeds = sorted(r['seed'] for r in runs)
    if len(set(seeds)) != len(seeds) or any(
            any(r[k] != v for k, v in record.items()) or len(r['us']) != len(runs[0]['us'])
            for r in runs):
        raise ValueError('Duplicate seed or noncomparable runs')
    eta = [r['eta'] for r in runs]
    return dict(mode=mode, **record, runs=len(runs), samples=len(runs[0]['us']),
                seeds=' '.join(map(str, seeds)),
                **{k: median(r[k] for r in runs) for k in METRICS},
                eta_min=min(eta), eta_max=max(eta), meets_95=sum(e >= .95 for e in eta),
                max_rel_l2=max(r['max_rel_l2'] for r in runs),
                max_abs=max(r['max_abs'] for r in runs))


def reference_data(folder):
    """Cross-check the manifest and each real stream against the CPU tables."""
    digest = hashlib.sha256((folder/'slices.json').read_bytes()).hexdigest()
    roots = {(r['family'], int(r['layer']), r['projection']): int(r['base_bytes'])
             for r in table(folder/'r12/placements.csv')}
    streams = {(r['family'], int(r['layer']), r['group'], r['target']): r
               for r in table(folder/'rates.csv')}
    return digest, roots, streams


def check_sizes(reference, info, family, layer, projection, controls):
    _, roots, streams = reference
    key = family, layer, projection
    for method in (['u8s', 'direct12'] if controls else ['u8s']):
        expected = [int(streams[key+(name,)][method+'_bytes']) for name in list(MODELS[family])[1:]]
        if info[method]['root'] != roots[key] or info[method]['streams'] != expected:
            raise ValueError(f'{method} stream sizes disagree with CPU verification at {key}')


def read_run(path, mode, builds, reference=None):
    meta = json.loads(path.with_suffix('.meta.json').read_text())
    a = bench_options(meta['argv'][1:])
    counters = mode.endswith('counters')
    if reference and meta['index'] != reference[0]:
        raise ValueError('Wrong checkpoint manifest')
    if (not a.joint or a.counters != counters or a.family != path.stem
            or a.rotate != ('rotate' in mode) or (not counters and a.controls != ('controls' in mode))):
        raise ValueError(f'Wrong benchmark mode for {path}')
    builds.add((meta['gpu'], meta['sm_count'], meta['torch'], meta['cuda'], meta['cublas'], meta['index'],
                *(meta['binaries'][name+'.so'] for name in ('joint','decode','pack','width','bandwidth')),
                *(meta['sources'][name] for name in ('bench.py','engine.py','suite.py','joint.py',
                                                     'metrics.py','layers.py','bandwidth.py','counters.py'))))
    rows = [json.loads(t) for t in path.read_text().splitlines()]
    if counters:
        with path.with_suffix('.csv').open() as raw:
            rows = aggregate(rows, raw, include_duration=True)
    groups = defaultdict(list)
    for r in rows:
        ids, _ = case(r['case'])
        if (r['family'] != a.family or r['projection'] != a.projection
                or r['models'] != [list(MODELS[a.family])[i] for i in ids]):
            raise ValueError(f'Misaligned projection or model order in {path}')
        groups[r['layer'], r['case']].append(r)
    layers = LAYERS[a.family] if a.rotate else [a.layer]
    if set(groups) != {(l, c) for l in layers for c in a.cases}:
        raise ValueError(f'Incomplete measurements in {path}')
    if reference:
        for layer in layers:
            info = meta['by_layer'][str(layer)] if a.rotate else meta
            check_sizes(reference, info, a.family, layer, a.projection, a.controls)
    for (layer, _), group in groups.items():
        info = meta['by_layer'][str(layer)] if a.rotate else meta
        validate_group(group, info, a.seed, 0 if counters else a.samples, a.controls)
        if counters:
            hardware_rates(group)
    return rows


def validate_seed_coverage(mode, groups):
    """Allow extra application replays per projection, always paired across cases."""
    coverage = {}
    for group in groups:
        key = group[0]['projection'] if mode == 'app_counters' else mode
        seeds = sorted(r['seed'] for r in group)
        if coverage.setdefault(key, seeds) != seeds:
            raise ValueError(f'Incomplete seed coverage for {mode} ({key})')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='Path to results/decode with CPU byte counts')
    modes = ('paired', 'rotate', 'controls', 'rotate_controls', 'steady',
             'counters', 'rotate_counters', 'cold_counters', 'app_counters')
    for mode in modes:
        p.add_argument('--'+mode, type=Path, nargs='+', default=[], metavar='RUN')
    args = p.parse_args()
    if not any(getattr(args, m) for m in modes):
        p.error('Supply at least one directory containing FAMILY.jsonl and FAMILY.meta.json')
    builds, times, traffic = set(), [], []
    reference = reference_data(args.reference) if args.reference else None
    for mode in modes:
        grouped = defaultdict(list)
        for root in getattr(args, mode):
            paths = sorted(root.glob('*.jsonl'))
            if not paths:
                raise ValueError(f'No runs in {root}')
            for path in paths:
                for r in read_run(path, mode, builds, reference):
                    grouped[tuple(r[k] for k in KEY)].append(r)
        validate_seed_coverage(mode, grouped.values())
        if mode.endswith('counters'):
            for group in grouped.values():
                if len({r['seed'] for r in group}) != len(group):
                    raise ValueError('Duplicate counter measurements')
                traffic.extend(dict(mode=mode, **{k: r[k] for k in KEY+FIXED+['seed']+HARDWARE})
                               for r in group)
        else:
            times.extend(summarize(mode, grouped[k]) for k in sorted(grouped))
    if len(builds) != 1:
        raise ValueError('Do not mix different binaries, harnesses or devices')
    args.out.mkdir(parents=True, exist_ok=True)
    if times:
        write(args.out/'timings.csv', times)
    if traffic:
        fields = ['mode', *KEY, 'seed']
        write(args.out/'traffic.csv', sorted(traffic, key=lambda r: tuple(r[k] for k in fields)))


if __name__ == '__main__':
    main()
