"""Decode benchmark conventions. All traffic is *logical*, not hardware counters."""
import numpy as np


def case(text):
    models, batches = text.split(':')
    ids = [int(x) for x in models]
    rows = [int(x) for x in batches.split(',')]
    if len(rows)==1:
        rows*=len(ids)
    if (not 1<=len(ids)<=8 or max(ids)>4 or len(ids)!=len(rows)
            or min(rows)<1 or max(rows)>32):
        raise ValueError(f'Invalid Decode case {text}')
    return ids,rows


def budget(n,d,rows,root_size,deltas):
    io = 2 * sum(rows) * (n+d)
    return len(rows)*n*d*2+io, root_size+sum(deltas)+io


def resident(method,root_size,streams,elements=None):
    # Independent matrices never fetch a shared root. If the root itself
    # is active, its own direct12 encoding is in the list exactly once.
    if method=='a8' and 0 not in streams:
        if not elements or elements>root_size:
            raise ValueError('Need the exact anchor prefix size')
        return sum(streams)+elements
    return sum(streams)+(0 if method=='direct12' else root_size)


def summary(ref,times,q_ref,q):
    t=float(np.median(times))
    base=float(np.median(ref))
    goal=base*q/q_ref
    return dict(p50_us=t, p95_us=float(np.percentile(times,95)), ref_us=base, goal_us=goal,
                speedup=base/t, eta=goal/t, tbps=q/t/1e6, ref_tbps=q_ref/base/1e6)


def unrolls(method,ids,rows,d,split,choices,g=1,packed_block=False):
    """U=0 is the general implementation. Never assume a root has a delta."""
    if method in ('c4','ans','ans1','ans2','ans4','ans8','ans8r') and 0 not in ids and max(rows)<=8:
        return [u for u in choices if u in (0,1)] or [1]
    if method not in ('u8','u8p','u8v','u8s') or 0 in ids:
        return [0]
    if max(rows)>8:
        if method!='u8p' and not (packed_block and in_block(method,max(rows),split,1,g,True)):
            return [0]
        choices=[u for u in choices if u<=2]
    return [u for u in choices if not u or ((method!='u8v' or u>=2) and not d%(16*split*u))] or [0]


def x_height(m):
    return 8 if m<=8 else 16 if m<=16 else 32


def in_block(method,m,split,u,g=1,pack_x=False):
    deep=method=='u8s' and m<=8 and ((u==8 and g==1) or (u==4 and g<=2))
    if not (method in ('u8','u8p','u8s') and 1<split<=(32 if m==1 else 16)
            and (u in (1,2,4) or deep)):
        return False
    if m==1:
        return True
    if not pack_x or method=='u8':
        return 1<m<=8 and u<=4
    return 1<m<=32 and (u<=2 or deep) and split*g*x_height(m)*16*4<=49152


def plans(method,ids,rows,d,split,g,choices,block,pack_x,root_code,tile_n=16,prefetch=False,wg=False):
    """Return only executable (unroll, CTA reduction) pairs for one case."""
    m=max(rows)
    if len(ids)%g:
        return []
    if wg:
        if ((root_code and (method!='u8s' or root_code!=32)) or g!=1 or split!=1
                or not block or pack_x or prefetch or tile_n!=64
                or method not in ('direct12','u8s','a8') or (0 in ids and method!='direct12')):
            return []
        return [(u,True) for u in choices if u in (4,8) and d%(16*u)==0]
    if prefetch and root_code==32:
        from widths import supported
        if not block or tile_n!=16 or (m>1 and not pack_x):
            return []
        return [(u,True) for u in choices if supported(method,ids,rows,d,g,split,u)]
    if prefetch:
        if (root_code or g!=1 or not block or split not in (1,4)
                or (m>1 and not pack_x) or method not in ('direct12','u8s','a8')
                or (0 in ids and method!='direct12')):
            return []
        if tile_n!=16:
            if tile_n not in (32,64) or m==1 or split!=1:
                return []
            return [(u,True) for u in choices if u in (1,2,4) and tile_n*u<=128 and d%(16*u)==0]
        return [(u,True) for u in choices if u in (2,4,8) and (u<8 or m<=8)
                and d%(16*split*u)==0]
    if method=='a8':
        if root_code or tile_n!=16 or g>4:
            return []
        if 0 not in ids and block and m<=8 and (m==1 or pack_x):
            variants=[(u,True) for u in choices if u in (1,2,4) and (g==1 or u<=2)
                      and d%(16*split*u)==0 and in_block('u8s',m,split,u,g,pack_x)]
            if variants:
                return variants
        return [(0,False)]
    if tile_n!=16:
        if (tile_n not in (32,64) or root_code or g!=1 or not block or (m>1 and not pack_x)
                or not (method=='direct12' or (method=='u8s' and 0 not in ids))):
            return []
        return [(u,True) for u in choices if u in (1,2) and d%(16*split*u)==0
                and in_block('u8s',m,split,u,tile_n//16,pack_x)]
    if method=='ans8r' and 0 not in ids and g<=4 and block and m<=8 and (m==1 or pack_x):
        variants=[(u,True) for u in choices if u in (1,2,4) and (g==1 or u<=2)
                  and d%(256*split)==0 and in_block('u8s',m,split,u,g,pack_x)]
        if variants:
            return variants
    if method=='direct12':
        if g!=1 or root_code:
            return []
        if block and (m==1 or pack_x):
            variants=[(u,True) for u in choices if u in (1,2,4) and d%(16*split*u)==0
                      and in_block('u8s',m,split,u,g,pack_x)]
            if variants:
                return variants
        return [(0,False)]
    if g>4 or 0 in ids:
        supported=(g in (1,2,4,5) and ids[0]==0 and ids.count(0)==1) or (g==8 and 0 not in ids)
        if (supported and g==len(ids) and block and not root_code and method=='u8s'
                and m<=8 and (m==1 or pack_x)):
            variants=[(u,True) for u in choices if u in (1,2) and d%(16*split*u)==0
                      and in_block(method,m,split,u,g,pack_x)]
            if variants:
                return variants
        return [] if g>4 else [(0,False)]
    if root_code==16:
        return [(0,False)]
    variants=[]
    if method=='u8s' and pack_x and m>1:
        # The two-kernel variant packs X and uses a global FP32 split buffer
        # if all partials do not fit within a single block.
        options=[u for u in choices if u==0 or d%(16*split*u)==0]
    else:
        options=unrolls(method,ids,rows,d,split,choices,g,pack_x and block)
    for u in options:
        use_block=block and in_block(method,m,split,u,g,pack_x)
        if u>4 and not (use_block and root_code==0):
            continue
        if u>2 and m>1 and pack_x and method in ('u8s','u8p') and not (
                method=='u8s' and use_block and root_code==0):
            continue
        if root_code!=32 or use_block:
            variants.append((u,use_block))
    return variants or [(0,False)]


def control_plan(method,ids,rows,d,root_code):
    """One optimized launch per participant, with a common reduction order."""
    s=next(i for i in (4,2,1) if d%((256 if method.startswith('ans') else 16)*i)==0)
    m=max(rows)
    pack=method in ('u8s','u8p','direct12','ans8r','a8') and m>1
    candidates=[4,2,1,0] if m<=8 and not root_code and 0 not in ids else [2,1,0]
    # Use the same unroll and reduction for the root and all leaves.
    valid=[plans(method,[i],[r],d,s,1,candidates,True,pack,root_code)
           for i,r in zip(ids,rows)]
    u,block=next((plan for plan in valid[0] if all(plan in v for v in valid)),(0,False))
    return s,u,block,pack and u>0


def replay_order(layers,variants,rng):
    """Randomize candidate order per layer while strictly cycling through layers."""
    columns=[]
    for layer in range(layers):
        order=list(range(layer*variants,(layer+1)*variants))
        rng.shuffle(order)
        columns.append(order)
    return [i for step in zip(*columns) for i in step]
