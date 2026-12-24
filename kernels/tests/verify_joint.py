"""Exercise the four-delta H20 layout, its weight export and mutable graph inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench import capture, check_output
from decode import Engine
from decode.dispatch import bf16
from baselines.reference import dense_reference
from decode.full import tiling


def same(a, b, context):
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise ValueError(('BF16 bits differ', context))


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected an invalid request to be rejected')


def verify(engine, cpu_reference=False):
    rng = np.random.default_rng(1222)
    torch.manual_seed(1222)
    checked = 0
    for n, d in ((16, 4096), (112, 4096), (1584, 4096), (6144, 4096),
                 (4096, 4096), (4096, 12288), (4096, 14336)):
        root = rng.integers(0x3801, 0x4000, (n, d), dtype='<u2')
        root[:, ::19] = 0
        root[2::5, 1::17] = 0x4080
        root[1::4] = 0x3800  # Low word collision with the Direct12 sentinel.
        root[-1, -8:] = 0x3700
        jitter = rng.integers(-128, 132, root.shape)
        targets = [root.copy(), root ^ np.uint16(15), root ^ np.uint16(32768),
                   (root.astype(np.int32) + jitter).clip(0, 0x40ff).astype('<u2')]
        bank = engine.pack_streams(root, targets)
        reject(lambda: engine.pack(root, targets[:3]))
        reject(lambda: engine.pack(root, targets + [root]))
        joint = bank.joint()
        if joint.size != bank.size:
            raise ValueError('Different resident bytes')
        del bank
        dense = [bf16(t) for t in [root] + targets]
        ref = [w.cpu().float() for w in dense] if cpu_reference else [w.float() for w in dense]
        for i, weight in enumerate(joint.restore()):
            same(weight, dense[i], (n, 'weight', i))
            checked += 1
        orders = [[4, 2, 3, 1]]
        for slot in range(5):
            ids = [3, 1, 4, 2]
            ids.insert(slot, 0)
            orders.append(ids)
        if n in (4096, 6144):
            orders = orders[:2]  # Both group sizes, with all activation heights.
        for ids in orders:
            k = len(ids)
            weights = [dense[i] for i in ids]
            for rows in ([1]*k, [2]*k, [1, 3, 2, 1, 4][:k], [2, 7, 1, 5, 4][:k], [8]*k):
                xs = [torch.randn(m, d, device='cuda', dtype=torch.bfloat16) for m in rows]
                dst = [x.new_empty((m, n)) for m, x in zip(rows, xs)]
                # Four variant requests go through public dispatch. Force the
                # fixed five-model kernel here even for selective specializations.
                prepare = joint.prepare_decode if k == 4 else joint.prepare_full
                cmd = prepare(xs, ids=ids, out=dst)
                direct = n == d == 4096 and k == 5 and max(rows) <= 4
                expected_scratch = 0 if direct else k*d*2*(1 << (max(rows)-1).bit_length())
                if cmd.out is not dst or cmd.scratch != expected_scratch:
                    raise ValueError('Unexpected buffer allocation')
                # Test the two large Gate/Up grids on smaller tensors too.
                # N=16 and 6144 cover both narrow projection specializations.
                if n in (112, 1584):
                    cmd.parts, cmd.p.tile_n = tiling(28672 if n == 112 else 24576, k)
                graph = capture(cmd)
                oracle = dense_reference(engine, weights, xs, cmd.parts)
                for _ in range(2):
                    for x in xs:
                        x.normal_()
                    for y in dst:
                        y.fill_(float('nan'))
                    graph.replay()
                    for y, expected in zip(dst, oracle()):
                        same(y, expected, (n, ids, rows))
                        checked += 1
                    if cpu_reference:
                        check_output([y.cpu() for y in dst], [x.cpu().float() @ ref[i].T for x, i in zip(xs, ids)])
                    else:
                        check_output(dst, [x.float() @ ref[i].T for x, i in zip(xs, ids)])
        reject(lambda: joint.prepare_decode(xs[:3]))
        reject(lambda: joint.prepare_decode(xs, ids=[1]*5))
        reject(lambda: joint.prepare_decode([xs[0].float()] + xs[1:]))
        reject(lambda: joint.prepare_decode([xs[0].new_empty(9, d)] + xs[1:]))
        reject(lambda: joint.prepare_decode(xs, out=dst[:4]))
        reject(lambda: joint.prepare_decode(xs, out=[dst[0]]*5))
        src = joint.data[:dst[0].numel()*2].view(torch.bfloat16).view_as(dst[0])
        reject(lambda: joint.prepare_decode(xs, out=[src]+dst[1:]))
        shared = xs[0].new_empty(max(xs[0].numel(), dst[0].numel()))
        x0 = shared[:xs[0].numel()].view_as(xs[0])
        alias = shared[:dst[0].numel()].view_as(dst[0])
        reject(lambda: joint.prepare_decode([x0]+xs[1:], out=[alias]+dst[1:]))
    # An arbitrary BF16 payload, including NaNs, is only compared as bits.
    mats = [rng.integers(0, 65536, (16, 4096), dtype='<u2') for _ in range(5)]
    joint = engine.pack(mats[0], mats[1:])
    for i, t in enumerate(joint.restore()):
        same(t, bf16(mats[i]), ('all patterns', i))
        checked += 1
    torch.cuda.synchronize()
    return checked


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build'))
    p.add_argument('--cpu-reference', action='store_true',
                   help='Run the FP32 reference on CPU so CUDA checks do not initialize cuBLAS')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        print('exact weight/output checks', verify(Engine(args.build, 1), args.cpu_reference))
