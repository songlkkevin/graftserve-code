"""Exhaustive CPU round-trips of the physical streams used by r12_suite.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import time

import numpy as np

from layers import MODELS, expected_shapes, load_shards, projection_sizes
from linear import matrix_from_model
from packing import Packer
from widths import LAYOUTS

FIELDS = 'family layer projection model layout elements bytes main_bytes short_escapes raw_escapes wrong'.split()


def count(stream, cfg, n):
    fixed = cfg.main_bytes(n)
    extra = stream.nbytes - fixed
    if cfg.compact:
        tags = stream[:n].view('<u4')
        total = int(np.count_nonzero(tags < (1 << 27)))
        full = extra//4-total
        short = total-full
    else:
        full, short = extra//8, 0
    if min(full,short)<0 or full+short>n//4 or extra!=4*short+8*full:
        raise ValueError('Inconsistent escape counts')
    return fixed,short,full


def measure(pk, a, b, layouts):
    n = a.size
    if b is None:
        stream = pk.pack('r12',a,None)
        y = pk.unpack('r12',a,stream)
        if not np.array_equal(y,a):
            raise ValueError('R12 base mismatch')
        fixed = n*3//2
        yield 'r12',n,stream.nbytes,fixed,0,(stream.nbytes-fixed)//16,0
        return
    for cfg in layouts:
        stream = cfg.pack(pk,a,b)
        y = cfg.unpack(pk,a,stream)
        if not np.array_equal(y,b):
            raise ValueError(f'{cfg.name} mismatch')
        yield cfg.name,n,stream.nbytes,*count(stream,cfg,n),0


def run(weights, pk, family, workers, layouts, selected):
    models = MODELS[family]
    root = next(iter(models))
    sizes = projection_sizes(family)

    def read(name):
        shards = models[name]['shards']
        tensors = load_shards(weights / name, shards, expected_shapes(family))
        print(f'Verified {name} ({len(shards)} shards)',flush=True)
        return name,tensors

    def job(key):
        layer, group, name = key
        a = matrix_from_model(data[root], layer, group)
        b = None if name == root else matrix_from_model(data[name], layer, group)
        if a.size != sizes[layer,group] or (b is not None and a.shape != b.shape):
            raise ValueError(f'Invalid projection {key}')
        return [(family,*key,*row) for row in measure(pk,a,b,layouts)]

    with ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(read, models))
        jobs = [(i,g,m) for i,g in sizes if not selected or i in selected for m in models]
        if not jobs:
            raise ValueError('Empty layer selection')
        start = time.monotonic()
        for j, rows in enumerate(pool.map(job,jobs),1):
            if j % 10 == 0 or j == len(jobs):
                print(f'{family} {j}/{len(jobs)} {time.monotonic()-start:.1f}s',flush=True)
            yield rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--library', type=Path, default=Path('build/pack.so'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--family', choices=MODELS, nargs='+', default=list(MODELS))
    p.add_argument('--layers', type=int, nargs='+')
    args = p.parse_args()
    pk = Packer(args.library)
    with args.output.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(FIELDS)
        for family in args.family:
            for rows in run(args.weights,pk,family,args.workers,LAYOUTS,args.layers):
                writer.writerows(rows)
                f.flush()


if __name__ == '__main__':
    main()
