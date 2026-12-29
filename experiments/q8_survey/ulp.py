"""Survey ordered BF16 distances, T2, and two C4 layouts. See ulp.md."""
import argparse
import csv
import ctypes as ct
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ['zero', 'gt7', 'gt31', 'gt127', 'sign_flip', 'c4_raw']
STATS = ['c4_mode', 'c4_low', 'c4_high', 'c4_extra', 'c4_raw', 'c4_slow',
         'c4_bytes', 'plane_bytes', 'tag_width', 'suffix_bits', 'escapes',
         'side_start', 'side_bytes', 'packed_bytes']
LEVELS = ['p50', 'p90', 'p95', 'p99', 'p999', 'max']


def measure(a, b, library='libulp.so'):
    fn = ct.CDLL(str(HERE / library)).ulp_measure
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 5
    fn.restype = ct.c_int
    if a.shape != b.shape or not all(
            x.dtype == '<u2' and x.flags.c_contiguous and x.ndim == 2 for x in (a, b)):
        raise ValueError('expected two C-contiguous BF16 matrices as little-endian uint16')
    data = [np.empty(shape, np.uint32) for shape in
            [(16, 65536), (65536,), (2, len(LABELS), 513), (1025,)]]
    stats = np.empty(len(STATS), np.uint64)
    err = fn(a.ctypes.data, b.ctypes.data, *a.shape,
             *(x.ctypes.data for x in data), stats.ctypes.data)
    if err:
        raise ValueError(f'ulp_measure failed ({err})')
    return (*data, dict(zip(STATS, map(int, stats))))


def measure_all(name):
    from survey_io import pairs
    out = Path(name)
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    for _, layer, group, a, b in pairs(name):
        path = out / f'{layer:02}_{group}.npz'
        h, dist, tiles, tails, stats = measure(a, b)
        np.savez_compressed(path.with_suffix('.tmp.npz'), h=h, dist=dist, tiles=tiles,
                            tails=tails, stats=list(stats.values()))
        path.with_suffix('.tmp.npz').replace(path)
        if not layer or (group == 'down' and (layer+1) % 4 == 0):
            print(name, layer, group, f'{time.monotonic()-start:.1f}s',
                  [stats[k] for k in ('c4_bytes', 'plane_bytes', 'packed_bytes')], flush=True)


def quantiles(h, prefix=''):
    cdf = h.cumsum()
    ranks = (np.array([500, 900, 950, 990, 999, 1000]) * int(cdf[-1]) + 999) // 1000
    return dict(zip((prefix+k for k in LEVELS), map(int, np.searchsorted(cdf, ranks))))


def entropy(h):
    nz = h[h > 0].astype(np.float64)
    n = nz.sum()
    return float(n * np.log2(n) - (nz * np.log2(nz)).sum()) if n else 0.


def load(name, layer, group):
    with np.load(Path(name) / f'{layer:02}_{group}.npz') as a:
        return (*[a[k] for k in ('h', 'dist', 'tiles', 'tails')],
                dict(zip(STATS, map(int, a['stats']))))


GROUPS = ('qkv', 'o', 'gate_up', 'down')


def check_guard(archive):
    def baseline(filename):
        with (archive / filename).open(newline='') as f:
            return {(int(r['layer']), r['group']): r for r in csv.DictReader(f)
                    if r['reference'] == 'qwen3' and r['target'] == 'qwen3-guard'}

    ulp, c4 = baseline('ulp.csv'), baseline('c4plane.csv')
    for layer in range(36):
        for group in GROUPS:
            h, dist, tiles, tails, stats = load('test', layer, group)
            a, b = ulp[layer, group], c4[layer, group]
            for key, original in zip(STATS[:8], ['mode', 'low_bits', 'high_bits', 'extra',
                                                 'raw', 'slow', 'old', 'bytes']):
                assert int(b[original]) == stats[key], (layer, group, key, b[original], stats[key])
            checks = dict(elements=dist.sum(), sign_flip=tiles[1, 4] @ np.arange(513))
            checks.update({f'le{k}': dist[:k+1].sum() for k in (2**i-1 for i in range(13))})
            checks.update(quantiles(dist, 'abs_'))
            for j, label in [(0, 'zero'), (2, 'gt31'), (3, 'gt127'), (4, 'flip')]:
                checks.update(quantiles(tiles[1, j], label+'_'))
            for k, v in checks.items():
                if k in a:
                    assert v == int(a[k]), (layer, group, k, v, a[k])
            assert abs(entropy(h.sum(axis=0)) / dist.sum() - float(a['entropy'])) < 1e-7
    print('Guard agrees with archive for 144 projections. New format verified bitwise.')


def self_test():
    rng = np.random.default_rng(192)
    a = np.arange(65536, dtype=np.uint16).reshape(128, -1)
    rng.shuffle(a.reshape(-1))

    def order(x):
        return np.where(x >= 32768, ~x, x ^ np.uint16(32768)).astype('i4')

    cases = [a, ~a, a ^ np.uint16(32768), rng.integers(65536, size=a.shape, dtype='u2')]
    for shift in (1, 17, 128, 32768):
        u = (order(a) + shift).astype('u2')
        cases.append(np.where(u >= 32768, u ^ np.uint16(32768), ~u))
    for b in cases:
        h, dist, tiles, tails, stats = measure(a, b)
        diff = order(b) - order(a)
        d = diff.astype('i2').astype('i4')
        z = np.where(d < 0, -2*d - 1, 2*d)
        np.testing.assert_array_equal(np.bincount(abs(diff.ravel()), minlength=65536), dist)
        exp = np.clip((a >> 7) & 255, 110, 125).astype('i4') - 110
        np.testing.assert_array_equal(np.bincount((exp * 65536 + z).ravel(), minlength=h.size),
                                      h.ravel())
        u, v = stats['c4_low'], stats['c4_high']
        masks = [diff == 0, abs(diff) > 7, abs(diff) > 31, abs(diff) > 127,
                 (a ^ b) >= 32768, z >= (1 << u) + (1 << v)]
        for i, w in enumerate((16, 32)):
            for j, mask in enumerate(masks):
                bins = mask.reshape(8, 16, -1, w).sum((1, 3))
                np.testing.assert_array_equal(np.bincount(bins.ravel(), minlength=513), tiles[i, j])
        assert tails @ np.arange(1025) == stats['side_bytes']
    print('8 synthetic cases passed on all 65,536 base patterns.')


class Total:
    """Pool histograms but retain within-projection entropy and dispersion."""

    def __init__(self):
        self.dist = np.zeros(65536, dtype='i8')
        self.tiles = np.zeros((2, len(LABELS), 513), dtype='i8')
        self.tails = np.zeros(1025, dtype='i8')
        self.stats = {k: 0 for k in STATS}
        self.bits = np.zeros(4)
        self.dispersion = np.zeros((2, len(LABELS), 2))
        self.count = 0
        self.tag_bits = 0

    def add(self, matrix):
        self.dist += matrix.dist
        self.tiles += matrix.tiles
        self.tails += matrix.tails
        for k in STATS:
            self.stats[k] += matrix.stats[k]
        self.bits += matrix.bits
        self.dispersion += matrix.dispersion
        self.count += matrix.count
        self.tag_bits += matrix.tag_bits

    @classmethod
    def matrix(cls, model, layer, group):
        h, dist, tiles, tails, stats = load(model, layer, group)
        n = int(dist.sum())
        assert n == 4096 * dict(qkv=6144, o=4096, gate_up=24576, down=12288)[group]
        result = cls()
        result.dist += dist
        result.tiles += tiles
        result.tails += tails
        result.stats = stats
        result.tag_bits = stats["tag_width"] * n
        result.count = 1
        z = h.sum(axis=0)
        assert z.sum() == n and dist[0] == z[0]
        by_byte = z.reshape(256, 256)
        result.bits[:] = (entropy(z), sum(map(entropy, h)),
                          entropy(by_byte.sum(axis=0)), entropy(by_byte.sum(axis=1)))
        assert tails.sum()*512 == n and tails @ np.arange(1025) == stats['side_bytes']
        events = result.tiles @ np.arange(513)
        expected = [dist[0], dist[8:].sum(), dist[32:].sum(), dist[128:].sum(),
                    events[1, 4], stats['c4_raw']]
        for i, size in enumerate((256, 512)):
            assert (result.tiles[i].sum(axis=1) * size == n).all()
            assert (events[i] == expected).all()
            for j, bins in enumerate(result.tiles[i]):
                p = events[i, j] / n
                result.dispersion[i, j] = (bins @ (np.arange(513)-size*p)**2, n*p*(1-p))
        assert tiles[0, 5, 33:].sum() == stats['c4_slow']
        return result

    def rows(self, model, layer, group):
        n = int(self.dist.sum())
        head = dict(model=model, layer=layer, group=group, elements=n)
        row = dict(head, matrices=self.count)
        row.update(quantiles(self.dist, 'abs_'))
        row['zero'] = int(self.dist[0])
        row['sign_flip'] = int(self.tiles[1, 4] @ np.arange(513))
        for k in (1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 16383, 32767):
            row[f'gt{k}'] = int(self.dist[k+1:].sum())
        for key, value in zip(('entropy', 'entropy_exp16', 'entropy_lo', 'entropy_hi'), self.bits):
            row[key] = round(float(value)/n, 8)
        row.update(self.stats)
        row['tag_width'] = round(self.tag_bits / n, 8) if self.count > 1 else self.stats['tag_width']
        if self.count > 1:
            for k in ('c4_mode', 'c4_low', 'c4_high'):
                row[k] = ''
        for codec in ('c4', 'plane', 'packed'):
            row[f'{codec}_bpw'] = round(8*self.stats[codec+'_bytes']/n, 8)
        row.update(quantiles(self.tails, 'side_bytes_'))
        row['side_over512'] = int(self.tails[513:].sum())
        details = []
        for i, size in enumerate((256, 512)):
            for j, label in enumerate(LABELS):
                bins = self.tiles[i, j]
                sse, var = self.dispersion[i, j]
                details.append(dict(head, tile=size, metric=label, tiles=n//size,
                                    events=int(bins @ np.arange(513)),
                                    empty=int(bins[0]), full=int(bins[size]),
                                    **quantiles(bins), gt32=int(bins[33:].sum()),
                                    dispersion=round(float(sse/var), 8) if var else ''))
        return row, details


def summarize(names, dest):
    dest.mkdir(parents=True, exist_ok=True)
    matrices, models, groups, tiles = [], [], [], []
    pooled = Total()

    def append(collector, obj, name, layer=-1, group='all'):
        row, entries = obj.rows(name, layer, group)
        collector.append(row)
        tiles.extend(entries)
        if group == 'all':
            print(name, row['elements'], row['entropy'], row['c4_bpw'],
                  row['plane_bpw'], row['packed_bpw'], flush=True)

    for name in names:
        total = Total()
        by_group = {g: Total() for g in GROUPS}
        for layer in range(36):
            for group in GROUPS:
                matrix = Total.matrix(name, layer, group)
                append(matrices, matrix, name, layer, group)
                total.add(matrix)
                by_group[group].add(matrix)
        for group, aggregate in by_group.items():
            append(groups, aggregate, name, group=group)
        append(models, total, name)
        pooled.add(total)
    if len(names) > 1:
        append(models, pooled, 'all')
    for suffix, rows in [('matrices', matrices), ('groups', groups),
                         ('models', models), ('tiles', tiles)]:
        with (dest / f'ulp_{suffix}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', nargs='+')
    parser.add_argument('--summarize', nargs='+')
    parser.add_argument('--dest', type=Path, default=Path('.'))
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--guard-archive', type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    for name in args.measure or ():
        measure_all(name)
    if args.guard_archive:
        check_guard(args.guard_archive)
    if args.summarize:
        summarize(args.summarize, args.dest)


if __name__ == '__main__':
    main()
