"""Run only on the selected CUDA test host. No model downloads or synthetic timing."""
from pathlib import Path
import argparse
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build'))
    p.add_argument('--methods', nargs='+', default=['c4','ans','ans1','ans2','ans4','ans8','ans8r','u8','u8p','u8v','u8s','a8'])
    args = p.parse_args()
    assert (args.build/'decode.so').exists(), 'CUDA implementation has not been built'
    from engine import Engine, bf16
    engine = Engine(args.build)
    rng = np.random.default_rng(1703)
    torch.manual_seed(31)
    n,d=128,512
    grid=np.arange(65536,dtype='<u2').reshape(n,d)
    zero=np.zeros_like(grid)
    def finite():
        return (torch.randn(n,d).bfloat16().view(torch.int16).numpy().view('<u2'))
    calls=0
    for method in ('a8','u8s','direct12'):
        root=finite()
        ts=(finite(),root^1,root,np.where(grid%7!=0,root^15,finite()))
        stored=engine.pack(method,root,ts)
        dense=[bf16(t) for t in ts]
        for rows in ([1]*4,[1,2,4,8],[2,9,16,1],[1,16,32,8]):
            x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
            if hasattr(engine,'hopper'):
                ref=engine.dense(dense,x,1,1)()
                for u in (4,8):
                    cmd=stored.linear(x,1,1,unroll=u,block=True,tile_n=64,wg=True)
                    for y,z in zip(cmd(),ref):
                        assert torch.equal(y.view(torch.int16),z.view(torch.int16)),(
                            'WGMMA',method,rows,u,(y.float()-z.float()).abs().max())
                    calls+=1
            for s in (1,4):
                ref=engine.dense(dense,x,1,s)()
                for u in ([2,4,8] if max(rows)<=8 else [2,4]):
                    cmd=stored.linear(x,1,s,unroll=u,block=True,pack_x=True,prefetch=True)
                    for y,z in zip(cmd(),ref):
                        assert torch.equal(y.view(torch.int16),z.view(torch.int16)),(method,rows,s,u)
                    calls+=1
                if max(rows)>1 and s==1:
                    for width in (32,64):
                        for u in ([1,2,4] if width==32 else [1,2]):
                            cmd=stored.linear(x,1,1,unroll=u,block=True,pack_x=True,prefetch=True,tile_n=width)
                            for y,z in zip(cmd(),ref):
                                assert torch.equal(y.view(torch.int16),z.view(torch.int16)),(method,rows,width,u)
                            calls+=1
    direct=engine.pack('direct12',grid,[grid,None,zero,grid^65535])
    for actual,target in zip(direct.restore(1,4),[grid,grid,zero,grid^65535]):
        np.testing.assert_array_equal(actual.view(torch.int16).cpu().numpy().view('<u2'),target)
        calls+=1
    weights=[finite() for _ in range(4)]
    direct=engine.pack('direct12',weights[0],[None,*weights[1:]])
    relative=engine.pack('u8s',finite(),weights)
    assert direct.size==sum(direct.sizes)
    for rows in ([1]*4,[2,8,4,1],[8,9,16,1],[32,17,8,4]):
        x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
        ref=engine.dense([bf16(w) for w in weights],x,1,4)()
        for u in ([0,1,2,4] if max(rows)<=8 else [0,1,2]):
            run=direct.linear(x,1,4,unroll=u,pack_x=True,block=bool(u))
            assert all(torch.equal(y,z) for y,z in zip(run(),ref)),(rows,u)
            calls+=1
        for width in (32,64):
            for u in (1,2):
                for w in (direct,relative):
                    run=w.linear(x,1,4,unroll=u,pack_x=True,block=True,tile_n=width)
                    assert all(torch.equal(y,z) for y,z in zip(run(),ref)),(rows,u,width)
                    calls+=1
    for method in args.methods:
        for a, targets in ((zero,[zero,grid,zero^65535,grid^65535]),
                           (grid,[grid,zero,grid^1,grid^32768])):
            w=engine.pack(method,a,targets)
            for group in (1,2,4):
                actual=w.restore(group,2)
                for i,b in enumerate(targets):
                    np.testing.assert_array_equal(actual[i].view(torch.int16).cpu().numpy().view('<u2'),b)
                calls+=1
        for bound in (1,8,20,60,120,265,10000):
            a=zero+0x3e00
            z=rng.integers(0,bound,size=(n,d),dtype='i4')
            b=(a+((z>>1)^-(z&1))).astype('<u2')
            w=engine.pack(method,a,[b])
            np.testing.assert_array_equal(w.restore(1,1)[0].view(torch.int16).cpu().numpy().view('<u2'),b)
            calls+=1
        a=finite()
        other=finite()
        targets=[a.copy(), None, other, np.where(grid%19!=0,a^1,other)]
        w=engine.pack(method,a,targets)
        originals=[bf16(a if b is None else b) for b in targets]
        for rows in ([1]*4, [1,2,4,1], [8,4,1,2], [16]*4,[32]*4):
            x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
            ref=[xi.float() @ t.float().T for xi,t in zip(x,originals)]
            for group in (1,2,4):
                for split in (1,2):
                    run=w.linear(x,group,split)
                    same=engine.dense(originals,x,group,split)
                    run()
                    same()
                    for i,(y,oracle) in enumerate(zip(run.out,same.out)):
                        assert torch.equal(y,oracle), (method,group,split,rows,i,'reduction order')
                        rel=(y.float()-ref[i]).norm()/ref[i].norm()
                        assert rel.item()<0.004, (method,group,split,rows,i,rel)
                    calls+=1
        if method in ('c4','ans','ans1','ans2','ans4','ans8','ans8r'):
            leaves=engine.pack(method,a,[other,a^1,a,targets[3]])
            dense=[bf16(t) for t in (other,a^1,a,targets[3])]
            x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in [1,4,2,8]]
            for g in (1,2,4):
                oracle=engine.dense(dense,x,g,2)()
                y=leaves.linear(x,g,2,unroll=1)()
                assert all(torch.equal(yy,zz) for yy,zz in zip(y,oracle))
                calls+=1
        if method in ('u8','u8p','u8v','u8s'):
            leaves=engine.pack(method,a,[other,a^1,a,targets[3]])
            dense=[bf16(t) for t in (other,a^1,a,targets[3])]
            for rows in ([1]*4,[1,4,2,8]):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                oracle=engine.dense(dense,x,1,2)()
                for g in (1,2,4):
                    trials=[(2,True),(4,True),(2,False),(4,False)] if method=='u8v' else [(1,False),(2,False),(4,False)]
                    for u,px in trials:
                        y=leaves.linear(x,g,2,unroll=u,pack_x=px)()
                        assert all(torch.equal(yy,zz) for yy,zz in zip(y,oracle))
                        calls+=1
        if method=='a8':
            for a in (grid,(grid&0x87ff)|0x3800,zero):
                p=engine.pack(method,a,[None,a,a^1,a^32768])
                for result,b in zip(p.restore(4,2),[a,a,a^1,a^32768]):
                    np.testing.assert_array_equal(result.view(torch.int16).cpu().numpy().view('<u2'),b)
                    calls+=1
            a=finite()
            ts=(other,a^1,a,np.where(grid%19!=0,a^1,other))
            leaves=engine.pack(method,a,ts)
            dense=[bf16(t) for t in ts]
        if method in ('ans8r','a8'):
            for rows in ([1]*4,[8,4,1,2]):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                oracle=engine.dense(dense,x,1,2)()
                for g,u in ((1,1),(1,2),(1,4),(2,1),(2,2),(4,1),(4,2)):
                    y=leaves.linear(x,g,2,unroll=u,block=True,pack_x=True)()
                    assert all(torch.equal(yy,zz) for yy,zz in zip(y,oracle))
                    calls+=1
        if method in ('u8','u8p','u8s'):
            for rows in ([1]*4,[8,2,1,4],[16]*4,[1,17,32,2]):
                if max(rows)>8 and method!='u8p':
                    continue
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                for s in (2,8):
                    oracle=engine.dense(dense,x,1,s)()
                    for g in (1,2,4):
                        for u in ([1,2,4] if max(rows)<=8 else [1,2]):
                            f=leaves.linear(x,g,s,unroll=u,block=max(rows)<=8)
                            assert all(torch.equal(yy,zz) for yy,zz in zip(f(),oracle))
                            if max(rows)<=8:
                                assert f.scratch==0
                            calls+=1
        if method in ('u8p','u8s'):
            for rows in ([1,2,4,1],[8]*4,[8,2,1,16],[1,17,32,2]):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                oracle=engine.dense(dense,x,1,4)()
                for g in (1,2,4):
                    for u in (1,2):
                        f=leaves.linear(x,g,4,unroll=u,block=True,pack_x=True)
                        assert all(torch.equal(yy,zz) for yy,zz in zip(f(),oracle)),(method,g,u,rows)
                        calls+=1
        if method=='u8s':
            for bits in (grid, (grid & 0x87ff)|0x3800, grid*0):
                base=engine.pack(method,bits,[None,bits,bits^1,grid],r12=True)
                got=base.restore(4,2)
                for result,truth in zip(got,[bits,bits,bits^1,grid]):
                    np.testing.assert_array_equal(result.view(torch.int16).cpu().numpy().view('<u2'),truth)
                calls+=1
            packed=engine.pack(method,a,[other,a^1,a,targets[3]],r12=True)
            for m in (1,4,16,32):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for _ in range(4)]
                ref=engine.dense(dense,x,1,4)()
                for g in (1,2,4):
                    f=packed.linear(x,g,4,unroll=1,block=True,pack_x=True)
                    assert all(torch.equal(yy,zz) for yy,zz in zip(f(),ref))
                    calls+=1
            for g in (1,2,4,5,8):
                ts=([None]+[a^1,other,a,targets[3]])[:g] if g<8 else [other,a^1,a,targets[3]]*2
                p=engine.pack(method,a,ts)
                for m in (1,8):
                    x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for _ in ts]
                    oracle=engine.dense([bf16(a if b is None else b) for b in ts],x,1,4)()
                    for u in (1,2):
                        run=p.linear(x,g,4,unroll=u,block=True,pack_x=m>1)
                        assert all(torch.equal(yy,zz) for yy,zz in zip(run(),oracle)),(g,m,u)
                        calls+=1
        if method=='u8s':
            for rows in ([1]*4,[1,2,4,1],[8]*4):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                ref=engine.dense(dense,x,1,4)()
                engine.order=1
                for g,u in ((1,4),(1,8),(2,4)):
                    f=leaves.linear(x,g,4,unroll=u,block=True,pack_x=True)
                    assert all(torch.equal(yy,zz) for yy,zz in zip(f(),ref)),(g,u,rows)
                    calls+=1
                engine.order=0
            for rows in ([1,4,2,8],[8,16,5,1],[21,32,16,1]):
                x=[torch.randn(m,d,device='cuda',dtype=torch.bfloat16) for m in rows]
                oracle=engine.dense(dense,x,1,4)()
                for order in (0,1,2,3):
                    engine.order=order
                    for g in (1,2,4):
                        for u in (1,2):
                            f=leaves.linear(x,g,4,unroll=u,block=False,pack_x=True)
                            assert all(torch.equal(yy,zz) for yy,zz in zip(f(),oracle)),(rows,order,g,u)
                            calls+=1
                    f=leaves.linear(x,2,4,unroll=1,block=True,pack_x=True)
                    assert all(torch.equal(yy,zz) for yy,zz in zip(f(),oracle)),(rows,order)
                    calls+=1
                engine.order=0
        torch.cuda.synchronize()
        print(f'{method}: PASS bitwise BF16, escapes, root, G=1/2/4, split=1/2, M=1..32 and ragged',flush=True)
    print('PASS',calls,'GPU checks on',torch.cuda.get_device_name())


if __name__ == '__main__':
    main()
