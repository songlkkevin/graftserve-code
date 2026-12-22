"""Run on the H20. Compare each specialized output with the same-split dense MMA."""
import argparse
from pathlib import Path

import numpy as np
import torch

from engine import Engine, bf16


def verify(e):
    assert hasattr(e,'bandwidth')
    rng=np.random.default_rng(2621)
    torch.manual_seed(2621)
    checks=0
    for n in (16,112,1584):
        base=rng.integers(0x3801,0x4000,(n,4096),dtype='<u2')
        base[::3,::13]=0x3700
        base[1::5,1::17]=0x4080
        base[:,::31]=0
        base[1::8]=0x3800
        targets=[base.copy(),base^np.uint16(15),base^np.uint16(32768),
                 (base.astype(np.int32)+rng.integers(-128,132,base.shape)).clip(0,0x40ff).astype('<u2')]
        bank=e.pack('u8s',base,targets,r12=True)
        dense=[bf16(t) for t in [base]+targets]
        for i,y in enumerate(bank.restore(1,1)):
            if not torch.equal(y.view(torch.int16),dense[i+1].view(torch.int16)):
                raise RuntimeError(('weight',n,i))
            checks+=1
        variants=[[1],[4],[2,4],[3,1,4],[3,4,2,1],[1,1,3,4]]
        for j in range(5):
            ids=[4,1,2,3]
            ids.insert(j,0)
            variants.append(ids)
        for ids in variants:
            k=len(ids)
            sub=bank.select([i-1 for i in ids])
            for rows in ([1]*k,[8]*k,[2,7,1,5,4][:k]):
                inputs=[torch.randn(m,4096,device='cuda',dtype=torch.bfloat16) for m in rows]
                weights=[dense[i] for i in ids]
                for sched in (['auto','individual'] if 0 not in ids and k>1 else ['auto']):
                    dst=[torch.empty(m,n,device='cuda',dtype=torch.bfloat16) for m in rows]
                    cmd=sub.prepare_decode(inputs,out=dst,schedule=sched)
                    if cmd.bandwidth is None or cmd.partial is not None or cmd.out is not dst:
                        raise ValueError(('wrong schedule',n,ids,sched))
                    if cmd.scratch!=cmd.bandwidth.workspace(k,4096):
                        raise ValueError(('scratch',cmd.scratch,k,cmd.bandwidth))
                    oracle=e.dense(weights,inputs,1,cmd.parts)
                    cmd()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        cmd()
                    for rep in range(2):
                        for x,y in zip(inputs,dst):
                            x.normal_()
                            y.fill_(float('nan'))
                        graph.replay()
                        for j,(a,b) in enumerate(zip(dst,oracle())):
                            if not torch.equal(a.view(torch.int16),b.view(torch.int16)):
                                raise RuntimeError(('replay',n,ids,rows,sched,rep,j,cmd.bandwidth))
                            checks+=1
        # The active base can have fewer than four siblings. Fallback must
        # share the original bank and honor the caller's output order.
        for ids,rows in [([0],[1]),([2,0,4],[2,6,1]),([3,2],[10,16])]:
            sub=bank.select([i-1 for i in ids])
            inputs=[torch.randn(m,4096,device='cuda',dtype=torch.bfloat16) for m in rows]
            cmd=sub.prepare_decode(inputs)
            assert cmd.bandwidth is None
            expected=e.dense([dense[i] for i in ids],inputs,1,cmd.parts)()
            for a,b in zip(cmd(),expected):
                if not torch.equal(a.view(torch.int16),b.view(torch.int16)):
                    raise RuntimeError(('fallback',n,ids,rows))
                checks+=1
    print(f'PASS {checks} exact weight, output and graph replay checks')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',type=Path,default=Path('build'))
    args=ap.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(Engine(args.build,order=1))
