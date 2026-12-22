"""Prepare the optional upstream ZipServ baseline without editing its checkout."""
import argparse
from pathlib import Path
import subprocess

REVISION = 'f69cea959005222bed64fc847bc3fcdcca32a904'


def extent(m):
    if not 1<=m<=32:
        raise ValueError('Expected 1..32 decode tokens')
    return 8 if m<=8 else 16 if m<=16 else 32


def directory(sizes,start):
    """Byte directory for the upstream sign, raw, bitmap and offset arrays."""
    if (len(sizes)!=7 or sizes[0]%16 or sizes[1]%16 or any(v<0 or v%8 for v in sizes)
            or not 0<=start<=248 or sum(sizes)+32>=2**32):
        raise ValueError('Bad triple-bitmap buffer layout')
    indices=[]
    size=32
    for length in sizes:
        indices.append(size)
        size+=length
    return indices+[start],size


def patch_host(src):
    # CUDA 12.1 lacks the host overload at this one CPU packing site.
    old = b'uint16_t bf16_bits = __bfloat16_as_ushort(val);'
    if src.count(old)!=1:
        raise ValueError('Expected the pinned ZipServ CPU packer')
    return src.replace(old, b'uint16_t bf16_bits; memcpy(&bf16_bits, &val, 2);')


def cpu_source(src):
    """Isolate the upstream host routine. BF16 values are copied as raw words."""
    src=src.replace(b'\r\n',b'\n')
    start=src.index(b'__host__ int InitBF16MatrixTripleBitmap(')
    end=src.index(b'\n}',src.index(b'return num_global_tiles;',start))+2
    body=patch_host(src[start:end])
    pad=b'__float2bfloat16(0.0f)'
    if body.count(pad)!=1:
        raise ValueError('Unexpected ZipServ padding constant')
    return (src[:src.index(b'#include')]+
            b'// Adapted by GraftServe for CPU checks only. BF16 values use raw uint16_t storage.\n'+
            body.replace(b'__host__ ',b'').replace(pad,b'uint16_t(0)').replace(b'__nv_bfloat16',b'uint16_t')+b'\n')


def selector_source(src):
    """Use ZipServ's own contiguous-range search when the top seven are disjoint."""
    src=src.replace(b'\r\n',b'\n')
    start=src.index(b'\nvoid analyzeExponentDistribution_BF16(')+1
    body=src[start:src.index(b'\n}',start)+2]
    load=b'uint16_t bits = __bfloat16_as_ushort(matrix[i]);'
    if body.count(load)!=1:
        raise ValueError('Expected the pinned ZipServ exponent selector')
    return (src[:src.index(b'#include')]+
            b'// Adapted by GraftServe. Use a raw bit copy on the host.\n'+
            b'#include <map>\n#include <iostream>\n#include <vector>\n'+
            body.replace(b'__nv_bfloat16',b'BF').replace(load,b'uint16_t bits; memcpy(&bits, matrix+i, 2);')+b'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cpu',action='store_true',help='Extract only the host encoder for CPU round trips')
    args=parser.parse_args()
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.checkout,text=True).strip()
    if revision!=REVISION:
        raise SystemExit('Use xxyux/ZipServ at '+REVISION)
    selector='kernel_benchmark/utils.h'
    subprocess.run(['git','diff','--exit-code','HEAD','--','csrc',selector],cwd=args.checkout,check=True)
    build=cpu_source if args.cpu else patch_host
    args.output.write_bytes(build((args.checkout/'csrc/L_API.cu').read_bytes()))
    args.output.with_name('zip_exponents.hpp').write_bytes(selector_source((args.checkout/selector).read_bytes()))
