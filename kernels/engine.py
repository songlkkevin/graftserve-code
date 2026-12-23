"""Small single-GPU harness. Prepare commands once, replay without allocating."""
import ctypes as ct
from pathlib import Path

import numpy as np
import torch

from bandwidth import bandwidth_plan
from packing import METHOD, Packer
from widths import BY_NAME, decode_plan, supported
from metrics import x_height, resident

PTR, INT = ct.c_void_p, ct.c_int


class Item(ct.Structure):
    _fields_ = [('delta',PTR),('x',PTR),('y',PTR),('rows',INT),('offset',INT)]


class Problem(ct.Structure):
    _fields_ = [('root',PTR),('partial',PTR),('packed_x',PTR),('n',INT),('d',INT),('k',INT),('rows',INT),('order',INT),
                ('tile_n',INT),('models',Item*8)]


def bf16(a):
    return torch.from_numpy(a.view('<i2')).to('cuda').view(torch.bfloat16)


class Command:
    """Keep all tensors referenced by captured kernel parameters alive."""
    def __init__(self, engine, method, root, streams, x, shape, group, parts,
                 dump=False, out=None, unroll=0, pack_x=False, block=False, root_code=0,tile_n=16,
                 prefetch=False,wg=False):
        self.wg=wg
        self.bandwidth=None
        if wg and (group!=1 or parts!=1 or pack_x or prefetch or dump or not block or tile_n!=64):
            raise ValueError('WGMMA needs one model, one partition, original X, 64 outputs per CTA')
        self.root_code=root_code
        self.width = root_code==32 and method in BY_NAME and (
            prefetch or method!='u8s' or (dump and hasattr(engine,'width')))
        if self.width and not hasattr(engine,'width'):
            raise ValueError('Build the Direct12 + ULP kernels with make width')
        self.block=block
        self.unroll=unroll
        n,d=shape
        self.engine, self.method, self.group, self.parts, self.dump = engine, method, group, parts, dump
        self.root, self.streams, self.x = root, streams, x
        k=len(streams)
        groups=(1,2,3,4,5) if self.width else (1,2,4,5,8)
        if not 1<=k<=8 or group not in groups or k%group or len(x)!=k:
            raise ValueError('Invalid group or model count')
        if parts<1 or d%(parts*(256 if method in ('ans','ans1','ans2','ans4','ans8','ans8r') else 16)) or n%16:
            raise ValueError('Unsupported split or projection shape')
        rows=[a.shape[0] for a in x]
        if any(a.shape != (m,d) or not 1<=m<=32 for m,a in zip(rows,x)):
            raise ValueError('Expected [1..32, D] inputs')
        if self.width and not dump and (not prefetch or not block or tile_n!=16 or wg
                or (max(rows)>1 and not pack_x) or not supported(
                    method,[int(t is not None) for t in streams],rows,d,group,parts,unroll)):
            raise ValueError('Unsupported Direct12 + ULP specialization')
        shapes=[(n,d) if dump else (m,n) for m in rows]
        self.out=out if out is not None else [
            torch.empty(s,device='cuda',dtype=torch.bfloat16) for s in shapes]
        if len(self.out)!=k or any(tuple(a.shape)!=s for a,s in zip(self.out,shapes)):
            raise ValueError('Wrong output shape')
        for t in [*self.out,*x]:
            if t.device!=engine.device or t.dtype!=torch.bfloat16 or not t.is_contiguous():
                raise ValueError('Need contiguous BF16 inputs/outputs on current device')
        self.partial=None
        if parts>1 and not dump and not block:
            if parts*sum(rows)*n>=2**31:
                raise ValueError('Split workspace index overflow')
            self.partial=torch.empty((parts,sum(rows),n),device='cuda',dtype=torch.float32)
        self.packed_x=None
        if pack_x and method=='u8v' and unroll:
            self.packed_x=torch.empty((sum(rows),d),device='cuda',dtype=torch.bfloat16)
        if pack_x and unroll and max(rows)>1 and (self.width or method in ('direct12','u8s') or (method in ('u8p','ans8r','a8') and block)):
            self.packed_x=torch.empty((k,x_height(max(rows)),d),device='cuda',dtype=torch.bfloat16)
        self.p=Problem(None if root is None else root.data_ptr(),
                       None if self.partial is None else self.partial.data_ptr(),
                       None if self.packed_x is None else self.packed_x.data_ptr(),n,d,k,sum(rows),
                       engine.order|(4 if prefetch else 0),tile_n)
        offset=0
        for i,(b,a,y,m) in enumerate(zip(streams,x,self.out,rows)):
            self.p.models[i]=Item(b.data_ptr() if b is not None else None,
                                  a.data_ptr(),y.data_ptr(),m,offset)
            offset+=m

    @property
    def scratch(self):
        return sum(a.numel()*a.element_size() for a in (self.partial,self.packed_x) if a is not None)

    def __call__(self):
        st=torch.cuda.current_stream().cuda_stream
        if self.bandwidth is not None:
            rc=self.engine.bandwidth.gs_bandwidth(ct.byref(self.p),self.group,self.parts,self.unroll,st)
        elif self.width:
            layout=BY_NAME[self.method]
            rc=self.engine.width.gs_width(ct.byref(self.p),layout.bits,int(layout.compact),
                                          self.group,self.parts,self.dump,self.unroll,st)
        elif self.method=='cublas':
            rc=self.engine.lib.gs_cublas(ct.byref(self.p),st)
        else:
            code=11 if self.method=='direct12' else METHOD[self.method]+self.root_code
            if self.wg:
                rc=self.engine.hopper.gs_wg(ct.byref(self.p),code,self.unroll,st)
            else:
                rc=self.engine.lib.gs_run(ct.byref(self.p),code,
                                          self.group,self.parts,self.dump,self.unroll,self.block,st)
        if rc:
            raise RuntimeError(f'{self.method} launch status {rc}')
        return self.out


class Packed:
    def __init__(self, engine, method, shape, root, streams, root_code=0):
        self.root_code=root_code
        self.engine, self.method, self.shape=engine,method,shape
        self.root, self.streams = root,streams

    def select(self, ids):
        active_root=self.root if self.method=='direct12' else None
        return Packed(self.engine,self.method,self.shape,self.root,
                      [self.streams[i] if i>=0 else active_root for i in ids],self.root_code)

    @property
    def sizes(self):
        return [s.numel() if s is not None else 0 for s in self.streams]

    @property
    def size(self):
        return resident(self.method,self.root.numel(),self.sizes,self.shape[0]*self.shape[1])

    def linear(self, x, group, parts, out=None,unroll=0,pack_x=False,block=False,tile_n=16,prefetch=False,wg=False):
        return Command(self.engine,self.method,self.root,self.streams,x,self.shape,group,parts,out=out,
                       unroll=unroll,pack_x=pack_x,block=block,root_code=self.root_code,
                       tile_n=tile_n,prefetch=prefetch,wg=wg)

    def joint(self):
        """Offline conversion for four fixed U8S variants with a shared Direct12 base."""
        from joint import Joint
        return Joint(self)

    def prepare_decode(self, x, out=None, *, schedule='auto'):
        """Prepare a reusable projection. Use generic to replay the width.so baseline.

        On supported shapes individual launches one kernel per variant slot.
        Shared decodes one base for all consumers. Auto falls back to the
        existing kernels for other shapes or if bandwidth.so is absent.
        """
        direct=self.method=='direct12'
        if not direct and (self.method!='u8s' or self.root_code!=32):
            raise ValueError('Expected a Direct12 base and U8S deltas')
        ids=[int(t is not None) for t in self.streams]
        rows=[a.shape[0] for a in x]
        n,d=self.shape
        plan=bandwidth_plan(ids,rows,n,d,schedule)
        fast=not direct and plan is not None and hasattr(self.engine,'bandwidth')
        if schedule in ('individual','shared') and not fast:
            raise ValueError('Need a supported Direct12 + U8S projection and make bandwidth')
        if fast:
            cmd=self.linear(x,plan.group,plan.parts,out=out,unroll=plan.unroll,
                            block=True,pack_x=True,prefetch=True)
            if plan.height==1 and plan.workspace(len(x),d):
                cmd.packed_x=torch.empty((len(x),d),device=self.engine.device,dtype=torch.bfloat16)
                cmd.p.packed_x=cmd.packed_x.data_ptr()
            cmd.bandwidth=plan
            return cmd
        if direct or ids==[0]:
            # The base already has the exact layout consumed by the Direct12
            # kernel. Alias it as the sole stream without another allocation.
            if not rows or len(rows)!=len(ids):
                raise ValueError('Need one input per model')
            unroll=8 if max(rows)<=8 else 4
            if n//16<=65535 and d%(64*unroll)==0:
                streams=self.streams if direct else [self.root]
                return Command(self.engine,'direct12',self.root,streams,x,self.shape,1,4,
                               out=out,unroll=unroll,block=True,pack_x=True,prefetch=True)
            if direct:
                return self.linear(x,1,1,out=out)
        plan=decode_plan(ids,rows,n,d)
        if plan is None:
            return self.linear(x,1,1,out=out)
        group,parts,unroll=plan
        return self.linear(x,group,parts,out=out,unroll=unroll,block=True,pack_x=True,
                           prefetch=True)

    def unpack_command(self, group, parts, out=None):
        dummy=torch.empty((1,self.shape[1]),device='cuda',dtype=torch.bfloat16)
        return Command(self.engine,self.method,self.root,self.streams,[dummy]*len(self.streams),
                       self.shape,group,parts,True,out=out,root_code=self.root_code)

    def restore(self, group, parts):
        return self.unpack_command(group,parts)()


class Engine:
    def __init__(self, build=Path('build'), order=0):
        self.build=Path(build).resolve()
        self.order=order
        self.device=torch.device('cuda',torch.cuda.current_device())
        self.packer=Packer(build/'pack.so')
        self.lib=ct.CDLL(str((build/'decode.so').resolve()))
        self.lib.gs_run.argtypes=[ct.POINTER(Problem),INT,INT,INT,INT,INT,INT,PTR]
        self.lib.gs_cublas.argtypes=[ct.POINTER(Problem),PTR]
        if (build/'width.so').is_file():
            self.width=ct.CDLL(str((build/'width.so').resolve()))
            self.width.gs_width.argtypes=[ct.POINTER(Problem),INT,INT,INT,INT,INT,INT,PTR]
            if (build/'bandwidth.so').is_file():
                self.bandwidth=ct.CDLL(str((build/'bandwidth.so').resolve()))
                self.bandwidth.gs_bandwidth.argtypes=[ct.POINTER(Problem),INT,INT,INT,PTR]
        if (build/'hopper.so').is_file():
            self.hopper=ct.CDLL(str((build/'hopper.so').resolve()))
            self.hopper.gs_wg.argtypes=[ct.POINTER(Problem),INT,INT,PTR]

    def pack(self, method, a, targets, r12=False, *, limit_size=False):
        if limit_size:
            if not r12 or method!='u8s':
                raise ValueError('The size cap requires a Direct12 base and U8S')
            layout,raw=self.packer.choose_streams(a,targets)
            root=torch.from_numpy(self.packer.pack('r12',a,None)).to('cuda')
            alias=root if layout=='direct12' else None
            streams=[alias if b is None else torch.from_numpy(b).to('cuda') for b in raw]
            return Packed(self,layout,a.shape,root,streams,0 if layout=='direct12' else 32)
        if method=='direct12' and not r12:
            direct=lambda w: torch.from_numpy(self.packer.pack('r12',w,None)).to('cuda')
            root=direct(a)
            return Packed(self,method,a.shape,root,[root if b is None else direct(b) for b in targets])
        if ((r12 and method not in BY_NAME) or (not r12 and method not in METHOD)
                or method in ('root','r12','anchor')):
            raise ValueError(method)
        kind='anchor' if method=='a8' else 'r12' if r12 else 'root'
        root=torch.from_numpy(self.packer.pack(kind,a,None)).to('cuda')
        def pack_one(b):
            if b is None:
                return None
            raw=self.packer.pack(method,a,b)
            if method=='c4':
                raw=np.pad(raw,(0,12))
            return torch.from_numpy(raw).to('cuda')
        return Packed(self,method,a.shape,root,[pack_one(b) for b in targets],32 if r12 else 0)

    def dense(self,weights,x,group=1,parts=1,cublas=False,out=None):
        if any(w.shape!=weights[0].shape or w.dtype!=torch.bfloat16 or not w.is_contiguous()
               or w.device!=self.device for w in weights):
            raise ValueError('Need equal contiguous GPU BF16 weights')
        method='cublas' if cublas else 'root'
        return Command(self,method,None,weights,x,weights[0].shape,group,parts,out=out)
