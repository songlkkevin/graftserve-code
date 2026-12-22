"""Optional xxyux/ZipServ triple-bitmap MM. Only its launch ABI is wrapped."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from zipserv_build import extent, REVISION, directory

P, I = ct.c_void_p, ct.c_int


class Layout(ct.Structure):
    _fields_=[(key,P) for key in ('sign','full','b1','b2','b3','medium','global_')]+[
        (key,I) for key in ('max_sign','max_full','start','n','d')]


class Matrix:
    def __init__(self,lib,attrs,buffers):
        self.lib,self.attrs,self.buffers=lib,attrs,buffers
        self.view=Layout(*[t.data_ptr() for t in buffers],*attrs)
        self.size=sum(t.numel() for t in buffers)+3*4

    def compressed_root(self):
        h,n=directory([a.numel() for a in self.buffers],self.view.start)
        header=torch.from_numpy(np.array(h,dtype='<u4').view('u1')).cuda()
        root=torch.cat([header,*self.buffers])
        if root.numel()!=n:
            raise ValueError('Bad ZipServ directory')
        return root

    def clone(self):
        return Matrix(self.lib,self.attrs,[a.clone() for a in self.buffers])

    def run(self,x,y,scratch=None,split=1):
        rc=self.lib.zip_run(ct.byref(self.view),torch.cuda.current_stream().cuda_stream,
                            None if x is None else x.data_ptr(),y.data_ptr(),
                            0 if x is None else len(x),None if scratch is None else scratch.data_ptr(),split)
        if rc:
            raise RuntimeError(f'ZipServ launch failed ({rc})')


def prepare(build,host,originals,ids,workers):
    lib=ct.CDLL(str((build/'zip.so').resolve()))
    lib.zip_pack.argtypes=[P,I,I,ct.POINTER(Layout)]
    lib.zip_free.argtypes=[ct.POINTER(Layout)]
    lib.zip_free.restype=None
    lib.zip_run.argtypes=[ct.POINTER(Layout),P,P,P,I,P,I]

    def pack(i):
        a=host[i]
        z=Layout()
        try:
            rc=lib.zip_pack(a.ctypes.data,*a.shape,ct.byref(z))
            if rc:
                raise ValueError(f'Unsupported ZipServ weights for {i} ({rc})')
            count=a.size//4096
            def copy(ptr,size):
                return np.ctypeslib.as_array((ct.c_ubyte*size).from_address(ptr)).copy()
            offsets=copy(z.global_,(count+1)*8).view('<i4').reshape(-1,2)
            high,full=map(int,offsets[-1])
            # L_Kernel.cuh prefetches tile_id_k+3 on the last iteration.
            # Two duplicate sentinels give both lookahead tiles zero length.
            offsets=np.pad(offsets,((0,2),(0,0)),mode='edge')
            arrays=[copy(z.sign,high),copy(z.full,2*full),
                    *[copy(p,a.size//8) for p in (z.b1,z.b2,z.b3)],
                    copy(z.medium,32*count),offsets.view('u1').reshape(-1)]
            return (z.max_sign,z.max_full,z.start,z.n,z.d),arrays
        finally:
            lib.zip_free(ct.byref(z))

    db={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(attrs,arrays) in zip(ids,pool.map(pack,ids)):
            db[i]=Matrix(lib,attrs,[torch.from_numpy(a).cuda() for a in arrays])
    # L_API.cu caches the launch size in a static per token bucket. Use the
    # same maxima for every participating matrix in this projection/process.
    for w in db.values():
        w.view.max_sign=max(q.attrs[0] for q in db.values())
        w.view.max_full=max(q.attrs[1] for q in db.values())
    for i,w in db.items():
        restored=torch.empty_like(originals[i])
        w.run(None,restored)
        if not torch.equal(restored.view(torch.int16),originals[i].view(torch.int16)):
            raise ValueError(f'ZipServ GPU restore does not match model {i}')
    info=dict(revision=REVISION,bytes={i:w.size for i,w in db.items()},
              params={i:w.attrs for i,w in db.items()},bitwise=True)
    return db,info


class Projection:
    def __init__(self,weights,x,split):
        self.weights,self.x,self.split=weights,x,split
        self.out=[]
        self.jobs=[]
        self.scratch=0
        for w,a in zip(weights,x):
            n,d=w.view.n,w.view.d
            m=extent(len(a))
            if d%(64*split):
                raise ValueError('Expected an integral number of 64-column tiles per split')
            params=dict(dtype=a.dtype,device=a.device)
            px=a if m==len(a) else torch.zeros((m,d),**params)
            py=torch.empty((m,n),**params)
            tmp=torch.empty((split,m,n),**params) if split>1 else None
            self.scratch+=2*((m*d+(m-len(a))*n if a is not px else 0)+(tmp.numel() if tmp is not None else 0))
            self.out.append(py[:len(a)])
            self.jobs.append((w,a,px,py,tmp))

    def __call__(self):
        for w,a,px,py,tmp in self.jobs:
            if a is not px:
                px[:len(a)].copy_(a)
            w.run(px,py,tmp,self.split)
        return self.out
