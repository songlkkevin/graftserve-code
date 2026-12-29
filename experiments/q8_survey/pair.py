"""CPU survey of raw BF16 modular subtraction, U8S and §13.2 fixed pair dictionaries.

From graftserve-code, with survey_io.py on PYTHONPATH:
    c++ -std=c++17 -O3 -march=native -fPIC -shared -I kernels \
        experiments/pair_delta/coverage.cpp experiments/q8_survey/pair_raw.cpp -o pair_native.so
    OPENBLAS_NUM_THREADS=1 python3 -B experiments/q8_survey/pair.py test --prior prior.csv
    OPENBLAS_NUM_THREADS=1 python3 -B experiments/q8_survey/pair.py s01 s02 --out results

Raw16 uses signed (target_bits - reference_bits) mod 65536 before ZigZag.
The pair dictionary represents the mod 2^32 difference of adjacent BF16 words.
Its hit rate counts pairs, overflow counts 512-weight packets, and the policy
switches entire matrices. Failed candidates have zero bytes. U8S on its own
excludes the wrapper. The policy and min-of-three include header and padding.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pair_delta'))
from delta import Codec, HEADER, check, info
from survey_io import pairs

SHAPES = {'qkv': (6144, 4096), 'o': (4096, 4096),
          'gate_up': (24576, 4096), 'down': (4096, 12288)}
CASES = [('fixed8', 0), ('wide9', 24), ('u8s', 0)]
COSTS = ('fixed', 'min_of_three', 'u8s', 'u8s_padded', 'raw_c4', 'raw_rans')


def distribution(h):
    """Nearest-rank quantiles of absolute signed raw16 differences."""
    n = int(h.sum())
    mag = h[:32769].copy()
    mag[1:-1] += h[:32768:-1]
    cdf = mag.cumsum()
    levels = (500, 900, 990, 999)
    q = np.searchsorted(cdf, [(n * p + 999) // 1000 for p in levels])
    return dict(zero=int(h[0]), raw_i8=int(h[:128].sum() + h[-128:].sum()),
                raw_p50=int(q[0]), raw_p90=int(q[1]), raw_p99=int(q[2]), raw_p999=int(q[3]))


def measure(codec, item):
    model, layer, group, a, b = item
    check(a)
    check(b)
    if a.shape != SHAPES[group] or a.shape != b.shape:
        raise ValueError((model, layer, group, a.shape, b.shape))
    n = a.size
    row = dict(model=model, layer=layer, group=group, elements=n, blocks=n // 512)
    counts = np.zeros(37, dtype=np.uint64)
    if codec.lib.pd_coverage(*a.shape, a.ctypes.data, b.ctypes.data, counts.ctypes.data):
        raise ValueError(('coverage', model, layer, group))
    # In coverage.cpp, slots 2 and 1 are 160 and 360 unique entries respectively.
    for fmt, slot in [('fixed8', 2), ('wide9', 1)]:
        fail, raw, total, peak, _, missing, _, _ = map(int, counts[8*slot:8*slot+8])
        row.update({fmt + '_failed': fail, fmt + '_raw_overflow': raw,
                    fmt + '_total_overflow': total, fmt + '_peak_missing': peak,
                    fmt + '_misses': missing})
    row['u8s_bytes'] = int(counts[32])
    row['u8s_escapes'] = (row['u8s_bytes'] - n) // 8
    # Evaluate every candidate, including any that the fixed priority would skip.
    valid = {}
    row['fixed_sha256'] = ''
    for fmt, copies in CASES:
        data = codec.pack(a, b, fmt, copies)
        size = 0 if data is None else data.size
        if (size == 0) != bool(row.get(fmt + '_failed', 0)):
            raise ValueError(('overflow mismatch', model, layer, group, fmt))
        if fmt == 'wide9' and size != counts[15]:
            raise ValueError(('wide9 length mismatch', model, layer, group))
        row[('u8s_padded' if fmt == 'u8s' else fmt) + '_bytes'] = size
        if size:
            if not np.array_equal(codec.unpack(a, data), b):
                raise ValueError(('round trip', model, layer, group, fmt))
            if fmt == 'u8s' and info(data)[3] - HEADER != row['u8s_bytes']:
                raise ValueError(('U8S length mismatch', model, layer, group))
            if not valid:
                row['fixed_sha256'] = hashlib.sha256(data).hexdigest()
            valid[fmt] = size
        del data
    row['chosen'] = next(iter(valid))
    row['fixed_bytes'] = valid[row['chosen']]
    row['min_of_three_bytes'] = min(valid.values())
    h = np.zeros(65536, dtype=np.uint64)
    sizes = np.zeros(2, dtype=np.uint64)
    rc = codec.lib.raw_sub(a.ctypes.data, b.ctypes.data, n, h.ctypes.data, sizes.ctypes.data)
    if rc or h.sum() != n:
        raise ValueError(('raw16 round trip', rc, model, layer, group))
    row['raw_c4_bytes'], row['raw_rans_bytes'] = map(int, sizes)
    p = h[h != 0] / n
    row['raw_entropy_bpw'] = float(-np.sum(p * np.log2(p)))
    row.update(distribution(h))
    return row, h


def summarize(model, rows, h):
    expected = {(l, g) for l in range(36) for g in SHAPES}
    if (len(rows) != 144 or {(r['layer'], r['group']) for r in rows} != expected
            or any(r['model'] != model for r in rows)):
        raise ValueError(('matrix coverage', model))
    def total(key):
        return sum(r[key] for r in rows)

    n = total('elements')
    out = dict(model=model, elements=n, matrices=len(rows), blocks=n // 512)
    for name in COSTS:
        out[name + '_bytes'] = size = total(name + '_bytes')
        out[name + '_bpw'] = 8 * size / n
    for fmt, _ in CASES:
        chosen = [r for r in rows if r['chosen'] == fmt]
        out[fmt + '_matrices'] = len(chosen)
        out[fmt + '_elements'] = sum(r['elements'] for r in chosen)
        if fmt != 'u8s':
            out[fmt + '_hit_fraction'] = 1 - total(fmt + '_misses') / (n // 2)
            out[fmt + '_failed_fraction'] = total(fmt + '_failed') / (n // 512)
            out[fmt + '_failed_matrices'] = sum(r[fmt + '_failed'] > 0 for r in rows)
    out['u8s_escape_fraction'] = total('u8s_escapes') / (n // 4)
    out['fallback_weight_fraction'] = out['u8s_elements'] / n
    out['raw_entropy_bpw'] = sum(r['elements'] * r['raw_entropy_bpw'] for r in rows) / n
    out.update(distribution(h))
    layer_bytes = [sum(r['fixed_bytes'] for r in rows if r['layer'] == i) for i in range(36)]
    out['layers_lt_6_5'] = sum(8 * s * 36 / n < 6.5 for s in layer_bytes)
    out['peak_layer'] = layer_bytes.index(max(layer_bytes))
    out['peak_bpw'] = 8 * max(layer_bytes) * 36 / n
    return out


def verify_control(rows, path):
    with path.open() as f:
        ref = {(int(r['layer']), r['group']): r for r in csv.DictReader(f)
               if r['target'] == 'qwen3-guard' and r['reference'] == 'qwen3'}
    for row in rows:
        old = ref.pop((row['layer'], row['group']))
        for k in ('elements', 'blocks', 'fixed8_bytes', 'wide9_bytes', 'wide9_failed',
                  'wide9_total_overflow', 'wide9_raw_overflow', 'u8s_bytes',
                  'u8s_padded_bytes', 'fixed_bytes'):
            if int(old[k]) != row[k]:
                raise ValueError((k, row, old))
    if ref:
        raise ValueError('Missing control projections')


def write(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def survey(model, codec, pool, workers):
    pending = deque()
    rows = []
    h = np.zeros(65536, dtype=np.uint64)
    def collect():
        row, counts = pending.popleft().result()
        rows.append(row)
        h[:] += counts
        if len(rows) % 24 == 0:
            print(model, len(rows), 'of 144', file=sys.stderr, flush=True)

    for item in pairs(model):
        pending.append(pool.submit(measure, codec, item))
        if len(pending) >= workers * 2:
            collect()
    while pending:
        collect()
    return rows, summarize(model, rows, h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+')
    parser.add_argument('--lib', type=Path, default=Path('pair_native.so'))
    parser.add_argument('--out', type=Path, default=Path('.'))
    parser.add_argument('--prior', type=Path, help='Prior matrices.csv for the Guard control')
    parser.add_argument('--workers', type=int, default=9, choices=range(1, 10))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    codec = Codec(args.lib)
    ptr = ct.c_void_p
    codec.lib.pd_coverage.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr]
    codec.lib.raw_sub.argtypes = [ptr, ptr, ct.c_size_t, ptr, ptr]
    with ThreadPoolExecutor(args.workers) as pool:
        for model in args.models:
            rows, summary = survey(model, codec, pool, args.workers)
            if model == 'test' and args.prior:
                verify_control(rows, args.prior)
            write(args.out / f'pair_{model}.csv', rows)
            write(args.out / f'pair_{model}_summary.csv', [summary])
            print(summary, flush=True)


if __name__ == '__main__':
    main()
