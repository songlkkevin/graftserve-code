"""CPU-side audit helpers shared by the Joint and Subset benchmarks."""
import csv
import hashlib
import math
from pathlib import Path

from benchmarks.layers import MODELS
from benchmarks.metrics import summary

METRICS = 'ref_us p50_us p95_us speedup ref_tbps tbps goal_us eta'.split()
HARDWARE = ('kernels dram_read dram_write dram_pct sm_pct '
            'reductions profile_ns dram_tbps dram_ratio').split()


def table(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'Empty table {path}')
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    """Use stable package-relative paths, independent of the checkout and build directories."""
    root = Path(__file__).resolve().parents[1]
    files = [root/'Makefile', root.parent/'compression/benchmark.py', root.parent/'compression/models.json']
    for folder in ('common', 'codec', 'decode', 'baselines', 'benchmarks'):
        files.extend(p for p in (root/folder).iterdir()
                     if p.is_file() and p.suffix in ('.py', '.cu', '.cuh', '.cpp', '.hpp'))
    return {p.relative_to(root.parent).as_posix().removeprefix('kernels/'): digest(p)
            for p in sorted(files)}


def checked_files(paths, *, subset=False):
    """Keep package paths distinct, including __init__.py in different directories."""
    required = {'joint.so', 'pack.so', 'decode.so'}
    if subset:
        required.add('subset.so')
    if 'benchmarks/bench.py' in paths:
        files = {Path(k).name if k.endswith('.so') else k: v for k, v in paths.items()}
        required.update({
            'Makefile', 'compression/models.json', 'compression/benchmark.py',
            'baselines/cublas.cu', 'baselines/dense.cu', 'baselines/direct12.cu',
            'baselines/reference.cuh', 'baselines/reference.py', 'common/abi.py',
            'common/stripe.cuh', 'common/operand.cuh',
            'common/problem.cuh', 'common/stream.cuh', 'codec/layout.cu', 'codec/layout.py',
            'codec/pack.cpp', 'codec/direct12.hpp', 'codec/u8s.hpp', 'codec/packing.py',
            'codec/direct12.cuh', 'codec/u8s.cuh', 'codec/layout.cuh',
            'decode/inputs.cuh', 'decode/full.cu', 'decode/full.py',
            'decode/dispatch.py', 'benchmarks/bench.py', 'benchmarks/suite.py',
            'benchmarks/metrics.py', 'benchmarks/layers.py', 'benchmarks/counters.py',
            'benchmarks/report_common.py',
        })
        if subset:
            required.update(('decode/selective.cu', 'decode/selective.py',
                             'benchmarks/subset_bench.py', 'benchmarks/subset_suite.py'))
    else:
        # Prior benchmark records used a single directory. Keep their original
        # basename-normalized fingerprint so archived reports remain reproducible.
        files = {Path(k).name: v for k, v in paths.items()}
        required.update(('joint.cu', 'stripe.cuh', 'decode.cu', 'pack.cpp', 'root12.hpp',
                         'byte.hpp', 'joint.py', 'bench.py', 'engine.py', 'suite.py',
                         'metrics.py', 'layers.py', 'packing.py', 'counters.py'))
        if subset:
            required.update(('subset.cu', 'joint_codec.cuh', 'subset.py',
                             'subset_bench.py', 'subset_suite.py'))
    if len(files) != len(paths) or any(len(v) != 64 for v in files.values()):
        raise ValueError('Ambiguous file names or incomplete hashes')
    missing = required - files.keys()
    if missing:
        raise ValueError('Missing library or source fingerprints: ' + ', '.join(sorted(missing)))
    return files


def validate_times(record, ref, samples):
    times = record['us']
    if (samples < 1 or len(times) != samples or len(ref) != samples
            or not all(0 < v < math.inf for v in times + ref)):
        raise ValueError('Incomplete or invalid event series')
    values = summary(ref, times, record['q_ref'], record['q'])
    if not all(math.isclose(record[k], v, rel_tol=1e-9) for k, v in values.items()):
        raise ValueError('Stored metrics disagree with raw CUDA events')


def hardware_rates(group):
    """Measured DRAM bytes per summed GPU kernel duration, separate from events."""
    for r in group:
        r['dram_tbps'] = (r['dram_read'] + r['dram_write']) / (1000 * r['profile_ns'])
    ref = next(r['dram_tbps'] for r in group if r['method'] == 'cublas')
    if not ref:
        raise ValueError('Expected measured cuBLAS DRAM traffic')
    for r in group:
        r['dram_ratio'] = r['dram_tbps'] / ref


def reference_data(folder):
    """Read rates.py --include-roots / linear.py output, or the published wide CSV."""
    digest = hashlib.sha256((folder/'slices.json').read_bytes()).hexdigest()
    rows = list(table(folder/'rates.csv'))
    if not rows:
        raise ValueError('Missing CPU stream sizes')
    if 'method' not in rows[0]:
        roots = {(r['family'], int(r['layer']), r['projection']): int(r['base_bytes'])
                 for r in table(folder/'r12/placements.csv')}
        streams = {(r['family'], int(r['layer']), r['group'], r['target']): r for r in rows}
        return digest, roots, streams

    roots, streams = {}, {}
    for r in rows:
        key = r['family'], int(r['layer']), r['group']
        method, name, size = r['method'], r['target'], int(r['bytes'])
        if (int(r['wrong']) or size <= 0 or r['reference'] != next(iter(MODELS[r['family']]))
                or (method == 'r12') != (name == r['reference'])):
            raise ValueError(f'Invalid CPU verification for {key} {name}')
        if method == 'r12' and key not in roots:
            roots[key] = size
        elif method in ('u8s', 'direct12'):
            entry = streams.setdefault(key+(name,), {})
            if method+'_bytes' in entry:
                raise ValueError(f'Duplicate {method} measurement for {key} {name}')
            entry[method+'_bytes'] = size
        else:
            raise ValueError(f'Unexpected or repeated CPU method {method} for {key}')
    if not roots:
        raise ValueError('Run rates.py with --include-roots or use linear.py')
    return digest, roots, streams


def check_sizes(reference, info, family, layer, projection, controls):
    _, roots, streams = reference
    key = family, layer, projection
    for method in (['u8s', 'direct12'] if controls else ['u8s']):
        expected = [int(streams.get(key+(name,), {}).get(method+'_bytes', 0))
                    for name in list(MODELS[family])[1:]]
        if not all(expected) or info[method]['root'] != roots.get(key) or info[method]['streams'] != expected:
            raise ValueError(f'{method} stream sizes disagree with CPU verification at {key}')
