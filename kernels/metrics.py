"""Decode benchmark conventions. All traffic is *logical*, not hardware counters."""
import numpy as np


def case(text):
    models, batches = text.split(':')
    ids = [int(x) for x in models]
    rows = [int(x) for x in batches.split(',')]
    if len(rows)==1:
        rows*=len(ids)
    if (not 1<=len(ids)<=5 or len(set(ids))!=len(ids) or max(ids)>4 or len(ids)!=len(rows)
            or min(rows)<1 or max(rows)>32):
        raise ValueError(f'Invalid Decode case {text}')
    return ids,rows


def budget(n,d,rows,root_size,deltas):
    io = 2 * sum(rows) * (n+d)
    return len(rows)*n*d*2+io, root_size+sum(deltas)+io


def summary(ref,times,q_ref,q):
    t=float(np.median(times))
    base=float(np.median(ref))
    goal=base*q/q_ref
    return dict(p50_us=t, p95_us=float(np.percentile(times,95)), ref_us=base, goal_us=goal,
                speedup=base/t, eta=goal/t, tbps=q/t/1e6, ref_tbps=q_ref/base/1e6)


def replay_order(layers,variants,rng):
    """Randomize candidate order per layer while strictly cycling through layers."""
    columns=[]
    for layer in range(layers):
        order=list(range(layer*variants,(layer+1)*variants))
        rng.shuffle(order)
        columns.append(order)
    return [i for step in zip(*columns) for i in step]
