"""H20 Direct12 + U8S plans. IDs here indicate delta presence, not model names."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BandwidthPlan:
    group: int
    parts: int
    unroll: int
    height: int
    individual: bool

    def workspace(self, k, d):
        """BF16 bytes for real-time activation packing. No matrix-sized scratch."""
        return k*d*2*self.height if self.height>1 or self.group>=4 else 0


def bandwidth_plan(ids, rows, n, d, schedule='auto'):
    """Return a compiled plan, or None for an existing general kernel.

    The individual schedule launches a different kernel for every active
    variant slot. The shared schedule decodes the same Direct12 fragment
    once in registers and updates all consumers in that block.
    """
    if schedule not in ('auto','generic','individual','shared'):
        raise ValueError('Unknown Direct12 + U8S schedule')
    if (not ids or len(rows)!=len(ids) or min(rows)<1 or max(rows)>32
            or any(i not in (0,1) for i in ids)):
        raise ValueError('Expected one valid token count per active stream')
    if (schedule=='generic' or max(rows)>8 or n<16 or n%16 or d!=4096
            or n*d>1<<29):
        return None
    k=len(ids)
    root_count=ids.count(0)
    if root_count:
        if k!=5 or root_count!=1 or schedule=='individual':
            return None
    elif k>4:
        return None
    h=1 if max(rows)==1 else 8
    if k==1 or schedule=='individual':
        return BandwidthPlan(1,8,4,h,True)
    if schedule=='auto' and n==4096 and k==4:
        # Keep the smaller-CTA O projection policy until separately measured.
        return None
    return BandwidthPlan(k,8 if k<=3 else 4,4 if k==2 else 2,h,False)
