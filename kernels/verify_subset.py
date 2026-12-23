"""Verify selective Decode, including order changes and mutable CUDA graphs."""
import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

from bench import check_output
from engine import Engine, bf16
from joint import dense_reference
from subset_bench import capture_batch
from verify_joint import reject, same


def matrices(n, d, rng):
    root = rng.integers(0x3801, 0x4000, (n, d), dtype='<u2')
    root[::7, ::13] = 0
    root[1::9] = 0x3800
    root[-1, -8:] = 0x3700
    jitter = rng.integers(-140, 140, root.shape, dtype=np.int16)
    varied = (root.astype(np.int32)+jitter).clip(0, 0x40ff).astype('<u2')
    return [root, root.copy(), root ^ np.uint16(7), root ^ np.uint16(32768), varied]


def verify_commands(engine, bank, dense, ids, rows, cpu):
    n, d = bank.shape
    weights = [dense[i] for i in ids]
    xs = [torch.randn(m, d, device='cuda', dtype=torch.bfloat16) for m in rows]
    out = None if len(ids) == 1 and rows[0] == 1 else [x.new_empty((m, n)) for m, x in zip(rows, xs)]
    cmd = bank.prepare_subset(xs, ids=ids, out=out)
    ys = cmd.out
    if ((out is not None and ys is not out) or len(ys) != len(ids) or cmd.p.root != bank.data.data_ptr()
            or cmd.weight_bytes != sum(bank.sizes[i] for i in ids)):
        raise ValueError('Unexpected buffers or stream sizes')
    expected = (len(ids)*cmd.height*d*2 if cmd.p.packed_x else 0)
    if cmd.scratch != expected:
        raise ValueError('Unexpected activation scratch')
    if len(ids) == 1 and (cmd.scratch or cmd.p.packed_x):
        raise ValueError('Base-only projection should not allocate a packed input')
    single_variants = all(m == 1 for i, m in zip(ids, rows) if i)
    specialized = d == 4096 and n != 6144 and single_variants and rows[ids.index(0)] > 4
    if cmd.use_joint != (len(ids) == 5 and not specialized):
        raise ValueError('Incorrect five-model route')
    if not cmd.use_joint:
        for g, slot in enumerate(sorted(ids)):
            src = ids.index(slot)
            item = cmd.p.models[g]
            if (item.x, item.y, item.rows) != (xs[src].data_ptr(), ys[src].data_ptr(), rows[src]):
                raise ValueError('The input/output descriptor changed slots')
            delta = bank.data.data_ptr()+768+(slot-1)*512 if slot else None
            if item.delta != delta:
                raise ValueError('Unexpected U8S packet offset')
    oracle = dense_reference(engine, weights, xs, cmd.parts)
    _, graph = capture_batch([cmd])
    for iteration in range(2):
        for x in xs:
            x.normal_()
        for y in ys:
            y.fill_(float('nan'))
        graph.replay()
        for y, ref in zip(ys, oracle()):
            same(y, ref, (ids, rows, n, d, iteration))
        if cpu:
            check_output([y.cpu() for y in ys], [x.cpu().float() @ w.cpu().float().T for x, w in zip(xs, weights)])
        else:
            check_output(ys, [x.float() @ w.float().T for x, w in zip(xs, weights)])
    return 2*len(ys)


def check_errors(bank):
    n, d = bank.shape
    x = torch.empty((1, d), device='cuda', dtype=torch.bfloat16)
    y = x.new_empty((1, n))
    prepare = bank.prepare_subset
    reject(lambda: prepare([x], ids=[1]))
    reject(lambda: prepare([x], ids=[0], out=[y, y]))
    for slots in ([0, 0], [1, 2], [0, 5], [0], [3, 0, 1]):
        reject(lambda: prepare([x, x], ids=slots))
    for bad in (x.float(), x.cpu(), x.new_empty(0, d), x.new_empty(9, d), x.new_empty(2, d+1)[:, 1:]):
        reject(lambda: prepare([x, bad], ids=[1, 0]))
        reject(lambda: prepare([bad], ids=[0]))
    reject(lambda: prepare([x, x], ids=[3, 0], out=[y]))
    reject(lambda: prepare([x, x], ids=[3, 0], out=[y, y]))
    alias = bank.data[:2*n].view(torch.bfloat16).view_as(y)
    reject(lambda: prepare([x], ids=[0], out=[alias]))
    reject(lambda: prepare([x, x], ids=[0, 1], out=[alias, y]))
    common = x.new_empty(max(n, d))
    reject(lambda: prepare([x, common[:d].view_as(x)], ids=[4, 0], out=[common[:n].view_as(y), y]))
    unaligned = x.new_empty(2*n+1)[1:].view(2, n)
    reject(lambda: prepare([x, x], ids=[0, 2], out=[unaligned[:1], y]))
    misaligned = x.new_empty(2*d+1)[1:].view(2, d)
    reject(lambda: prepare([x, misaligned], ids=[0, 2]))


def inactive(engine, dense, bank):
    # Replace inactive tags by valid zero ULP deltas in this diagnostic
    # buffer only. Neither active outputs nor the selected lengths may change.
    n, d = bank.shape
    main = bank.data[:n*d*11//2].view(-1, 2816)
    checks = 0
    for slot in range(1, 5):
        position = 768+(slot-1)*512
        tags = main[:, position:position+512]
        saved = tags.clone()
        tags.fill_(128)
        others = [i for i in range(4, 0, -1) if i != slot]
        for active in range(1, 4):
            ids = others[:active]+[0]
            checks += verify_commands(engine, bank, dense, ids, [1]*active+[8], True)
        tags.copy_(saved)
    return checks


def run(engine, short, cpu, split):
    rng = np.random.default_rng(1223)
    torch.manual_seed(1223)
    checks = graphs = 0
    shapes = [(112, 4096), (4096, 4096), (6144, 4096), (4096, 12288), (4096, 14336)]
    # Exercise each reduction family under the sanitizers without running
    # every permutation on the full-size matrices.
    reduced = {
        (4096, 4096): {2:[[1, 1]], 3:[[8, 6, 1]], 4:[[5, 4, 3, 2]], 5:[[1, 1, 1, 1, 7]]},
        (6144, 4096): {3:[[4, 3, 2]], 4:[[1, 1, 1, 1]]},
        (4096, 12288): {3:[[5, 3, 8]], 4:[[1, 2, 2, 2]]},
        (4096, 14336): {4:[[2, 1, 4, 3]]},
    }
    for n, d in (shapes[:1] if short and not split else shapes):
        mats = matrices(n, d, rng)
        packed = engine.pack('u8s', mats[0], mats[1:], r12=True)
        bank = packed.joint()
        if sum(bank.sizes) != packed.size or packed.size != bank.size:
            raise ValueError('Expected a single bank without padding')
        del packed
        dense = [bf16(t) for t in mats]
        del mats
        for i, w in enumerate(bank.restore()):
            same(w, dense[i], ('weight', n, d, i))
            checks += 1
        check_errors(bank)
        if n == 112:
            checks += inactive(engine, dense, bank)
            graphs += 12
        for k in range(2, 6):
            for slots in combinations(range(1, 5), k-1):
                if n != 112 and slots != tuple(range(1, k)):
                    continue
                ids = (*slots[::-1], 0)
                patterns = [[m]*k for m in (1, 2, 4, 8)] + [[7, 1, 3, 2, 5][:k], [1]*(k-1)+[8]]
                if short and n != 112:
                    patterns = reduced[n, d].get(k, [])
                for rows in patterns:
                    checks += verify_commands(engine, bank, dense, ids, rows, cpu)
                    graphs += 1
                if n == 112 and not short:
                    for order in permutations(ids):
                        checks += verify_commands(engine, bank, dense, order, list(range(1, k+1)), cpu)
                        graphs += 1
        # Last use of this bank. Replace all four U8S streams, including their
        # literal pools, leaving the Direct12 main and literal regions intact.
        main_bytes = n*d*11//2
        root_literals = bank.sizes[0] - n*d*3//2
        bank.data[:main_bytes].view(-1, 2816)[:, 768:].fill_(192)  # +64 ULP, never the base
        bank.data[main_bytes+root_literals:].zero_()
        for m in (range(1, 9) if n == 112 or not short else (1, 8)):
            checks += verify_commands(engine, bank, dense, [0], [m], cpu)
            graphs += 1
        print(f'N={n} D={d} verified', flush=True)
        del dense, bank
    torch.cuda.synchronize()
    print(f'{graphs} graphs, {checks} exact weight and output checks')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, default=Path('build'))
    p.add_argument('--short', action='store_true', help='Small CPU-checkable tensors for sanitizers')
    p.add_argument('--split', action='store_true', help='Cover O, QKV and both Down widths in --short mode')
    p.add_argument('--cpu-reference', action='store_true')
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Engine(args.build, 1), args.short, args.cpu_reference or args.short, args.split)
