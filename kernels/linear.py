"""Round-trip the physical Decode layouts on all linear layers, entirely on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import csv
from pathlib import Path
import sys

import numpy as np

from layers import MODELS, expected_shapes, load_shards, projection_keys, projection_sizes
from packing import Packer, check
from rates import roundtrip
from decode_report import METHODS, ADDITIONAL


def matrix_from_model(tensors,layer,group):
    parts=[tensors[k] for k in projection_keys(layer,group)]
    return np.concatenate(parts,axis=0) if len(parts)>1 else np.ascontiguousarray(parts[0])


class ZipServ:
    def __init__(self,library):
        self.fn=ct.CDLL(str(library.resolve())).zip_measure
        self.fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_uint64)]

    def measure(self,a):
        check(a)
        result=(ct.c_uint64*4)()
        rc=self.fn(a.ctypes.data,*a.shape,result)
        if rc==-2:
            return None
        if rc:
            raise ValueError(f'ZipServ CPU verification failed ({rc})')
        return tuple(result)


def measure(family,weights,packer,workers):
    models=MODELS[family]
    root=next(iter(models))
    shapes=expected_shapes(family)
    sizes=projection_sizes(family)

    def read(name):
        shards=models[name]['shards']
        tensors=load_shards(weights/name,shards,shapes)
        print(f'Verified {name} ({len(shards)} shards)',file=sys.stderr,flush=True)
        return name,tensors

    def job(key):
        layer,group,name=key
        if isinstance(packer,ZipServ):
            a=matrix_from_model(data[name],layer,group)
            sizes_zip=packer.measure(a)
            if sizes_zip is None:
                print(f'Non-contiguous top exponents: {key}',file=sys.stderr,flush=True)
                return [(family,root,name,layer,group,'zip',a.size,None,None,None,None,None,None)]
            size,*params=sizes_zip
            return [(family,root,name,layer,group,'zip',a.size,size,8*size/a.size,0,*params)]
        a=matrix_from_model(data[root],layer,group)
        b=None if name==root else matrix_from_model(data[name],layer,group)
        if a.size!=sizes[layer,group] or (b is not None and b.shape!=a.shape):
            raise ValueError(f'Invalid projection {key}')
        rows=[]
        for method in (['anchor','r12'] if b is None else METHODS+ADDITIONAL):
            size=roundtrip(packer,method,a,b)
            rows.append((family,root,name,layer,group,method,a.size,size,8*size/a.size,0))
        return rows

    with ThreadPoolExecutor(workers) as pool:
        data=dict(pool.map(read,models))
        jobs=[(i,g,m) for i,g in sizes for m in models]
        for i,result in enumerate(pool.map(job,jobs),1):
            if i%20==0:
                print(f'{family} {i}/{len(jobs)} projections',file=sys.stderr,flush=True)
            yield result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--library',type=Path)
    p.add_argument('--zip-only',action='store_true',help='Measure the pinned upstream host encoder separately')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    packer=(ZipServ(a.library or Path('build/zip_cpu.so')) if a.zip_only else
            Packer(a.library or Path('build/pack.so')))
    with a.output.open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        base='family reference target layer group method elements bytes bpw wrong'.split()
        writer.writerow(base+(['max_sign','max_full','start'] if a.zip_only else []))
        for family in MODELS:
            for rows in measure(family,a.weights,packer,a.workers):
                writer.writerows(rows)
                f.flush()
