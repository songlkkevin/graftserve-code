"""Rebuild and round-trip the actual GPU layouts on CPU. No CUDA needed."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.layers import LAYERS, GROUPS, MODELS, matrix
from codec.packing import Packer


def roundtrip(packer,method,root,target):
    """Size one verified stream. Independent 12-bit targets use the root codec."""
    if method=='direct12':
        root,method=target,'r12'
    standalone=method == 'r12'
    encoded=packer.pack(method,root,None if standalone else target)
    restored=packer.unpack(method,root,encoded)
    wrong=np.count_nonzero(restored!=(root if standalone else target))
    if wrong:
        raise ValueError(f'{method}: {wrong} incorrect BF16 words')
    return encoded.nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--library', type=Path, default=Path('build/pack.so'))
    p.add_argument('--methods', nargs='+', choices=('u8s', 'direct12'), default=['u8s', 'direct12'])
    p.add_argument('--include-roots', action='store_true',
                   help='Also verify the shared Direct12 root, once per projection')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    index = json.loads(args.manifest.read_text())
    packer = Packer(args.library)

    def job(t):
        family, root, model, layer, group = t
        a = matrix(args.cache / root,index[root],layer,group)
        b = None if model==root else matrix(args.cache / model,index[model],layer,group)
        results=[]
        for method in (('r12',) if model==root else args.methods):
            size=roundtrip(packer,method,a,b)
            results.append((*t,method,a.size,size,8*size/a.size,0))
        return results

    jobs = [(family, names[0], target, layer, group)
            for family, models in MODELS.items() for names in [list(models)]
            for layer in LAYERS[family] for group in GROUPS
            for target in (names if args.include_roots else names[1:])]
    with args.output.open('w',newline='') as f, ThreadPoolExecutor(args.workers) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('family reference target layer group method elements bytes bpw wrong'.split())
        for rows in pool.map(job,jobs):
            out.writerows(rows)
            f.flush()


if __name__ == '__main__':
    main()
