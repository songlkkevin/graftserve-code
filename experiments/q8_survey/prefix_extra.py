"""Use identical exponent-conditioned suffix tables with raw modular deltas and XOR."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np

import ulp

KINDS = {1: 'raw', 2: 'xor'}
FIELDS = ulp.STATS[8:]  # The eight C4 columns are specific to the T2 survey.
GRIDS = [(i, g) for i in range(36) for g in ulp.GROUPS]


def run(a, b, kind):
    return ulp.measure(a, b, library=f'prefix_{kind}.so')


def check(guard=False):
    rng = np.random.default_rng(775)
    a = np.arange(65536, dtype='u2').reshape(128, -1)
    rng.shuffle(a.ravel())

    def order(x):
        return np.where(x >= 32768, ~x, x ^ np.uint16(32768))

    def zig(delta):
        d = delta.view('i2').astype('i4')
        return np.where(d < 0, -2*d - 1, 2*d)

    exp = np.clip((a >> 7) & 255, 110, 125).astype('i4') - 110
    for b in (a, ~a, a ^ np.uint16(32768), a + np.uint16(1),
              rng.integers(65536, size=a.shape, dtype='u2')):
        for kind, z in enumerate((zig(order(b) - order(a)), zig(b - a), a ^ b)):
            h = run(a, b, kind)[0]
            expected = np.bincount((exp * 65536 + z).ravel(), minlength=h.size)
            np.testing.assert_array_equal(h.ravel(), expected)
    print('All three symbol histograms and bitwise recovery passed on 5 x 65536 patterns.')
    if not guard:
        return
    from survey_io import pairs
    _, i, g, a, b = next(pairs('test'))
    ref = ulp.load(Path('../ulp/test'), i, g)
    for kind in range(3):
        measured = run(a, b, kind)
        if kind == 0:
            for actual, wanted in zip(measured[:-1], ref[:-1]):
                np.testing.assert_array_equal(actual, wanted)
            assert measured[-1] == ref[-1]
        print('Guard', i, g, kind, measured[-1]['packed_bytes'])


def measure(name):
    from survey_io import pairs
    start = time.monotonic()
    values = np.empty((len(GRIDS), len(KINDS), len(FIELDS)), dtype='i8')
    tails = np.empty((len(GRIDS), len(KINDS), 1025), dtype='u4')
    counts = np.empty(len(GRIDS), dtype='i8')
    for index, (_, layer, group, a, b) in enumerate(pairs(name)):
        assert GRIDS[index] == (layer, group)
        counts[index] = a.size
        for j, kind in enumerate(KINDS):
            _, _, _, hist, stats = run(a, b, kind)
            assert hist.sum() * 512 == a.size
            assert hist @ np.arange(1025) == stats['side_bytes']
            assert (stats['side_start'] + stats['side_bytes'] + 255) // 128 * 128 == stats['packed_bytes']
            values[index, j] = [stats[k] for k in FIELDS]
            tails[index, j] = hist
        if not layer or (group == 'down' and (layer+1) % 4 == 0):
            print(name, layer, group, f'{time.monotonic()-start:.1f}s',
                  values[index, :, -1].tolist(), flush=True)
    assert index+1 == len(GRIDS)
    tmp = Path(f'{name}.tmp.npz')
    np.savez_compressed(tmp, counts=counts, values=values, tails=tails)
    tmp.replace(f'{name}.npz')


def summarize(names, dest):
    dest.mkdir(parents=True, exist_ok=True)
    matrices, models = [], []

    def row(model, layer, group, n, values, histograms):
        entry = dict(model=model, layer=layer, group=group, elements=n)
        for name, v, hist in zip(KINDS.values(), values, histograms):
            stats = dict(zip(FIELDS, map(int, v)))
            stats['tag_width'] = round(stats['tag_width']/n, 8)
            assert int(hist.sum()) * 512 == n
            assert int(hist @ np.arange(1025)) == stats['side_bytes']
            size = stats.pop('packed_bytes')
            data = dict(bytes=size, bpw=round(8*size/n, 8), **stats,
                        **ulp.quantiles(hist, 'side_bytes_'), side_over512=int(hist[513:].sum()))
            entry.update({f'{name}_{k}': val for k, val in data.items()})
        return entry

    n_total = 0
    pooled = np.zeros((len(KINDS), len(FIELDS)), dtype='i8')
    pooled_tails = np.zeros((len(KINDS), 1025), dtype='i8')
    for name in names:
        with np.load(f'{name}.npz') as f:
            counts, v, h = f['counts'], f['values'], f['tails'].astype('i8')
        n = int(counts.sum())
        assert n == 6945767424
        v[:, :, 0] *= counts[:, None]
        for i, (layer, group) in enumerate(GRIDS):
            matrices.append(row(name, layer, group, int(counts[i]), v[i], h[i]))
        totals, tails = v.sum(axis=0), h.sum(axis=0)
        models.append(row(name, -1, 'all', n, totals, tails))
        pooled += totals
        pooled_tails += tails
        n_total += n
    if len(names) > 1:
        models.append(row('all', -1, 'all', n_total, pooled, pooled_tails))
    for suffix, entries in [('matrices', matrices), ('models', models)]:
        with (dest / f'prefix_{suffix}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, entries[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    for r in models:
        print(r['model'], r['raw_bpw'], r['xor_bpw'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--guard', action='store_true', help='Also check an existing Guard result in ../ulp/test.')
    parser.add_argument('--measure', nargs='+')
    parser.add_argument('--summarize', nargs='+')
    parser.add_argument('--dest', type=Path, default=Path('.'))
    args = parser.parse_args()
    if args.self_test or args.guard:
        check(args.guard)
    for model in args.measure or []:
        measure(model)
    if args.summarize:
        summarize(args.summarize, args.dest)
