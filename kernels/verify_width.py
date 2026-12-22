"""On the designated H20, test Direct12 + fixed-width ULP without timing."""
import argparse
from pathlib import Path
import numpy as np
import torch

from engine import Engine, bf16
from widths import BY_NAME, supported


def verify_replay(engine, gen):
    """Paired loads, variable D, unpaired fallback and reordered root."""
    checks=0
    for d in (48,192,384,4096,14336):
        base=gen.integers(0x3801,0x3fff,size=(32,d),dtype='<u2')
        targets=[(base+gen.integers(-k,k,base.shape)).astype('<u2') for k in (1,12,128,550)]
        bank=engine.pack('u8s',base,targets,r12=True)
        for ids in ([1,2,3,4],[2,1,0,3,4]):
            active=bank.select([i-1 for i in ids])
            w=[bf16(([base]+targets)[i]) for i in ids]
            x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16)
               for m in [2,7,1,4,8][:len(ids)]]
            cmd=active.prepare_decode(x)
            if d%128==0 and (cmd.group!=len(ids) or cmd.scratch!=len(ids)*d*16):
                raise ValueError('Expected the paired input kernel and unchanged scratch')
            oracle=engine.dense(w,x,1,cmd.parts)
            cmd()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cmd()
            for _ in range(2):
                for t in x:
                    t.normal_()
                graph.replay()
                if not all(torch.equal(y.view(torch.int16),z.view(torch.int16))
                           for y,z in zip(cmd.out,oracle())):
                    raise ValueError(('graph replay',d,ids))
                checks+=1
    return checks


def verify_dispatch(engine, gen):
    """Run the O projection policy and the zero-copy, base-only fast path."""
    checks=0
    n=d=4096
    base=gen.integers(0x3800,0x4000,size=(n,d),dtype='<u2')
    base[::83,::29]=0x37ff
    targets=[base^mask for mask in (1,64,128,0x8100)]
    bank=engine.pack('u8s',base,targets,r12=True)
    for ids,method,group in (([1,2,3,4],'u8s',2),([0],'direct12',1)):
        active=bank.select([i-1 for i in ids])
        weights=[bf16(([base]+targets)[i]) for i in ids]
        for m in (1,8):
            x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for _ in ids]
            out=[torch.empty(m,n,device='cuda',dtype=torch.bfloat16) for _ in ids]
            cmd=active.prepare_decode(x,out=out)
            if (cmd.method,cmd.group,cmd.parts)!=(method,group,4) or cmd.out is not out:
                raise ValueError(('dispatch or output mismatch',ids,m,cmd.method,cmd.group))
            if ids==[0] and (cmd.unroll!=8 or cmd.streams[0] is not bank.root
                             or active.size!=bank.root.numel()):
                raise ValueError('Expected a single reference to the original Direct12 buffer')
            oracle=engine.dense(weights,x,1,cmd.parts)
            cmd()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cmd()
            for _ in range(2):
                for t in x:
                    t.normal_()
                graph.replay()
                if not all(torch.equal(y.view(torch.int16),z.view(torch.int16))
                           for y,z in zip(out,oracle())):
                    raise ValueError(('O projection replay',ids,m))
                checks+=1
    return checks


def verify_storage_choice(engine):
    """Automatic selection keeps only one device format and preserves row order."""
    checks=0
    for d in (48,1024):
        base=np.full((32,d),0x3c21,dtype='<u2')
        for mask,layout in ((1,'u8s'),(0x8000,'direct12')):
            targets=[base^mask,base^(mask|2)]
            bank=engine.pack('u8s',base,targets,r12=True,limit_size=True)
            if bank.method!=layout:
                raise ValueError(('wrong projection layout',d,mask,bank.method))
            part=bank.select([1,-1,0])
            expected=[bf16(t) for t in (targets[1],base,targets[0])]
            if part.size!=bank.root.numel()+sum(bank.sizes):
                raise ValueError('Base counted twice or omitted')
            if layout=='direct12' and part.streams[1] is not bank.root:
                raise ValueError('Independent path must alias the same base')
            for y,z in zip(part.restore(1,1),expected):
                if not torch.equal(y.view(torch.int16),z.view(torch.int16)):
                    raise ValueError(('selection changed BF16 bits',d,mask))
                checks+=1
            for m in (1,8,16,32):
                x=[torch.randn(h,d,device='cuda',dtype=torch.bfloat16) for h in (m,1,m)]
                run=part.prepare_decode(x)
                ref=engine.dense(expected,x,1,run.parts)
                if not all(torch.equal(y.view(torch.int16),z.view(torch.int16))
                           for y,z in zip(run(),ref())):
                    raise ValueError(('selection changed projection',d,mask,m))
                checks+=1
    return checks


def verify(engine, methods):
    gen = np.random.default_rng(20261222)
    torch.manual_seed(2103)
    n,d = 64,1024
    grid = np.arange(n*d,dtype='<u2').reshape(n,d)
    word = np.zeros_like(grid)
    # Each of the 65536 BF16 bit patterns can occur in any representation.
    common = ((grid & 0x81ff) | 0x3c00).copy()
    common.flat[::117] = 0x37ff
    common.flat[::281] = 0x4000
    common[:16,:16] = 0x3c00  # legal zero low-byte tag in Direct12
    counts = 0
    # The first launch whose 128-thread unpack would have grid.y == 65536.
    if 'u8s' in methods:
        counts+=verify_replay(engine,gen)
        counts+=verify_dispatch(engine,gen)
        counts+=verify_storage_choice(engine)
        edge = np.full((16384,4096), 0x3c21, dtype='<u2')
        edge[-1,-1] = 0x7fff
        raw = engine.pack('u8s',edge,[None],r12=True)
        if not torch.equal(raw.restore(1,1)[0].view(torch.int16),bf16(edge).view(torch.int16)):
            raise ValueError('large-grid Direct12 round-trip failure')
        del raw,edge
        counts += 1
    for name in methods:
        bits = BY_NAME[name].bits
        for root, targets in ((grid,[None,word,grid^65535,grid^32768]),
                              (word,[grid,None,grid^65535,grid^32768]),
                              (common,[None,common^1,grid,common^32768])):
            packed = engine.pack(name,root,targets,r12=True)
            for output,expected in zip(packed.restore(1,1),targets):
                truth = root if expected is None else expected
                actual = output.view(torch.int16).cpu().numpy().view('<u2')
                if not np.array_equal(actual,truth):
                    raise ValueError(f'{name} weight error, words={np.count_nonzero(actual!=truth)}')
                counts += 1
        # Three of four warps are live in the last CTA. Check half-row
        # permutation including the last column, not just aligned large D.
        edge = common[:16,:48].copy()
        target = (edge + np.arange(edge.size,dtype='<u2').reshape(edge.shape)).astype('<u2')
        small = engine.pack(name,edge,[target,None],r12=True)
        for y,r in zip(small.restore(1,1),(target,edge)):
            if not torch.equal(y.view(torch.int16),bf16(r).view(torch.int16)):
                raise ValueError(f'{name} partial CTA mismatch')
            counts += 1
        scale = 1 << (bits-1)
        targets = []
        for low,high in [(-1,2),(-scale,scale),(-scale-2,scale+2),(-2*scale,2*scale)]:
            a = (common+gen.integers(low,high,common.shape)).astype('<u2')
            a.flat[::83] ^= 0x8000
            a.flat[::199] = 0
            targets.append(a)
        packed = engine.pack(name,common,targets,r12=True)
        truth = [bf16(x) for x in targets]
        for y,r in zip(packed.restore(1,1),truth):
            if not torch.equal(y.view(torch.int16),r.view(torch.int16)):
                raise ValueError(f'{name} boundary values')
            counts += 1
        if name=='u8s':
            originals=[bf16(common),*truth]
            # Non-first root, K=3, and the manual single-warp path. Replay
            # after changing X to verify that no stale packed activations leak.
            for ids in ([1],[1,3],[1,2,3],[3,1,0,2],[1,2,3,4],[1,2,0,3,4]):
                selected=packed.select([i-1 for i in ids])
                weights=[originals[i] for i in ids]
                for rows in ([1]*len(ids),[8,1,3,5,2][:len(ids)],[32]*len(ids)):
                    x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                    run=selected.prepare_decode(x)
                    oracle=engine.dense(weights,x,1,run.parts)
                    for _ in range(2):
                        for t in x:
                            t.normal_()
                        if not all(torch.equal(y.view(torch.int16),z.view(torch.int16))
                                   for y,z in zip(run(),oracle())):
                            raise ValueError(('automatic dispatch',ids,rows))
                        counts+=1
            for ids in ([1,2,3],[1,0],[0,1,2],[3,1,0,2],[1,2,0,3,4]):
                active=packed.select([i-1 for i in ids])
                weights=[originals[i] for i in ids]
                for rows in ([1]*len(ids),[1,8,3,5,2][:len(ids)]):
                    x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                    ref=engine.dense(weights,x,1,4)()
                    run=active.linear(x,len(ids),4,unroll=2,pack_x=True,block=True,prefetch=True)
                    if not all(torch.equal(y.view(torch.int16),z.view(torch.int16)) for y,z in zip(run(),ref)):
                        raise ValueError(('active root or triple',ids,rows))
                    counts+=1
        for rows in ([1]*4,[1,2,4,1],[8]*4,[2,9,16,1],[1,16,32,8]):
            x = [torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
            if name=='u8s' and hasattr(engine,'hopper'):
                ref = engine.dense(truth,x,1,1)()
                for u in (4,8):
                    run=packed.linear(x,1,1,unroll=u,block=True,wg=True,tile_n=64)
                    for y,z in zip(run(),ref):
                        if not torch.equal(y.view(torch.int16),z.view(torch.int16)):
                            raise ValueError(('WGMMA',name,rows,u))
                    counts += 1
            for s in (1,2,4,8,16):
                for active in (False,True):
                    ids = [0,2,3,4] if active else [1,2,3,4]
                    plans = [(g,u) for g in (1,2,4) for u in (1,2,4,8)
                             if supported(name,ids,rows,d,g,s,u)]
                    if not plans:
                        continue
                    ref = engine.dense([bf16(common),*truth[1:]] if active else truth,x,1,s)()
                    group = packed.select([i-1 for i in ids])
                    if group.size != packed.root.numel()+sum(group.sizes):
                        raise ValueError('base must be charged once')
                    for g,u in plans:
                        run = group.linear(x,g,s,unroll=u,pack_x=True,block=True,prefetch=True)
                        for y,z in zip(run(),ref):
                            if not torch.equal(y.view(torch.int16),z.view(torch.int16)):
                                raise ValueError((name,active,rows,s,g,u,(y.float()-z.float()).abs().max().item()))
                        counts += 1
        print(name, 'OK', counts, 'cumulative checks', flush=True)
    print('PASS', counts, 'Direct12 + ULP checks on',torch.cuda.get_device_name())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build'))
    p.add_argument('--methods', nargs='+', choices=BY_NAME, default=list(BY_NAME))
    a = p.parse_args()
    torch.set_num_threads(1)
    verify(Engine(a.build,order=1),a.methods)
