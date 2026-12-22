"""Physical layouts for the fixed-width ULP study. Inputs are raw BF16 words."""
from dataclasses import dataclass


BITS = tuple(range(4, 12))


@dataclass(frozen=True)
class Layout:
    bits: int
    compact: bool = False

    def __post_init__(self):
        if self.bits not in BITS or (self.compact and self.bits != 8):
            raise ValueError(f'Unsupported width or exception format: {self}')

    @property
    def name(self):
        return f'u{self.bits}s' + ('c' if self.compact else '')

    def main_bytes(self, count):
        """Fixed fields plus aligned 32-bit offsets. Raw tuples follow."""
        region = 2048 if self.compact else 4096
        slots = (count+region-1)//region if self.compact or self.bits < 8 else 0
        return count*self.bits//8 + ((slots+1)//2)*8

    def pack(self, packer, root, target):
        return packer.pack(self.name, root, target)

    def unpack(self, packer, root, stream):
        return packer.unpack(self.name, root, stream)


LAYOUTS = tuple([Layout(bits) for bits in BITS] + [Layout(8, True)])
BY_NAME = {cfg.name: cfg for cfg in LAYOUTS}


def supported(method, ids, rows, d, group, parts, unroll):
    """The compiled register tiles in width.cu, including shared FP32 reduction."""
    if (method not in BY_NAME or not 1 <= len(ids) <= 8 or len(rows) != len(ids)
            or min(rows)<1 or max(rows)>32 or group not in (1,2,3,4,5) or len(ids)%group
            or parts not in (1,2,4,8,16)
            or unroll not in (1,2,4,8) or d<16 or d%(16*parts*unroll)):
        return False
    height = next(x for x in (1,8,16,32) if max(rows)<=x)
    if parts==1:
        return (method=='u8s' and height>8 and 0 not in ids
                and (group,unroll) in ((1,4),(2,2)))
    if parts*group*height*16*4 > 49152:
        return False
    if 0 in ids and group>1:
        return (method=='u8s' and height<=8 and group==len(ids)
                and list(ids).count(0)==1 and unroll==2)
    if group in (3,5):
        return method=='u8s' and group==3 and height<=8 and unroll==2
    if method != 'u8s':
        return height<=8 and ((group==1 and unroll==4) or (group==2 and unroll==2))
    if height>8:
        return group<=2 and unroll==2
    return group*unroll<=8


def decode_plan(ids,rows,n,d):
    """H20 U8S dispatch. Return (models per CTA, K partitions, unroll).

    A zero model ID denotes the root. Each nonzero ID has its own U8S
    stream. Shapes outside the staged kernels use the generic R12 path.
    """
    if not ids or len(ids)!=len(rows):
        raise ValueError('Need one input per model')
    k,m=len(ids),max(rows)
    if m>8:
        # Two consumers won the 16-row Qwen3 Gate/Up calibration.
        preferred=(2,1,2) if k==4 and m<=16 and (n,d)==(24576,4096) else (1,1,4)
    elif k==1 and 0 not in ids:
        preferred=1,4,4
    elif k==4 and 0 not in ids and n==4096 and d in (4096,12288,14336):
        # Down and O have fewer output stripes. Two smaller CTAs give
        # better occupancy here, with the same logical weight bytes.
        preferred=2,4,2
    else:
        preferred=k,4,2
    for cfg in (preferred,(2,4,2),(1,4,2),(1,2,2)):
        if supported('u8s',ids,rows,d,*cfg):
            return cfg
    return None
