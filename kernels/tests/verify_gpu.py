"""Verify Direct12 reconstruction and fused Decode on one CUDA device."""
import argparse
from pathlib import Path

import numpy as np

from decode import Engine
from decode.dispatch import bf16


def capture(fn):
    import torch
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph


def same(a, b, context):
    import torch
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise ValueError(('BF16 bits differ', context))


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected an invalid request to be rejected')


def verify(engine):
    import torch
    torch.manual_seed(31)
    all_bits = np.arange(65536, dtype='<u2').reshape(128, 512)
    cases = [all_bits, np.zeros_like(all_bits), all_bits ^ 65535,
             (all_bits & 0x87ff) | 0x3800]
    packed = engine.pack_independent(cases[0], cases[1:])
    active = packed.select([-1, 0, 1, 2])
    assert active.size == packed.root.numel() + sum(packed.sizes)
    checked = 0
    for actual, expected in zip(active.restore(1, 4), cases):
        same(actual, bf16(expected), 'Direct12 weight bits')
        checked += 1

    # D=512 exercises every prefetch height, D=240 the generic MMA fallback.
    for d in (512, 240):
        weights = [torch.randn(128, d).bfloat16().view(torch.int16).numpy().view('<u2')
                   for _ in range(5)]
        packed = engine.pack_independent(weights[0], weights[1:])
        ids = [3, -1, 2, 1, 0]
        active = packed.select(ids)
        dense = [bf16(weights[i+1]) for i in ids]
        for rows in ([1]*5, [1, 2, 4, 8, 3], [2, 9, 16, 1, 2], [1, 16, 32, 8, 7]):
            x = [torch.randn(m, d, device='cuda', dtype=torch.bfloat16) for m in rows]
            output = [xi.new_empty(m, 128) for xi, m in zip(x, rows)]
            cmd = active.prepare_decode(x, out=output)
            assert cmd.out is output and cmd.parts == (4 if d == 512 else 1)
            assert bool(cmd.scratch) == (d == 512 and max(rows) > 1)
            oracle = engine.dense(dense, x, parts=cmd.parts)
            graph = capture(cmd)
            for _ in range(2):
                for xi in x:
                    xi.normal_()
                for y in output:
                    y.fill_(float('nan'))
                graph.replay()
                for y, ref in zip(output, oracle()):
                    same(y, ref, ('Direct12 MMA', d, rows))
                    checked += 1
                for a, w, y in zip(x, dense, output):
                    ref = a.float() @ w.float().T
                    err = y.float() - ref
                    assert err.norm() <= 0.004 * ref.norm()
                    assert err.abs().max() <= 0.01 * ref.abs().max() + 1.e-6
                    checked += 1
        reject(lambda: active.prepare_decode(x[:-1]))
        reject(lambda: active.prepare_decode(x, out=[output[0]]*len(x)))
        reject(lambda: engine.dense(dense, x, parts=7))
    # The historical four-variant case, with the real D and a small synthetic N.
    weights = [torch.randn(128, 4096).bfloat16().view(torch.int16).numpy().view('<u2')
               for _ in range(5)]
    bank = engine.pack_independent(weights[0], weights[1:])
    x = [torch.randn(1, 4096, device='cuda', dtype=torch.bfloat16) for _ in range(4)]
    cmd = bank.prepare_decode(x)
    assert (cmd.parts, cmd.unroll, cmd.p.order) == (4, 8, 1)
    assert cmd.block and not cmd.scratch
    oracle = engine.dense([bf16(w) for w in weights[1:]], x, parts=cmd.parts)
    for y, ref in zip(cmd(), oracle()):
        same(y, ref, 'Direct12 D=4096')
        checked += 1
    torch.cuda.synchronize()
    return checked


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build'))
    args = p.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        print('Direct12 checks', verify(Engine(args.build, 1)))
