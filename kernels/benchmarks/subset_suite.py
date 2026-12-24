"""Cases and options shared by the GPU harness and the CPU auditor."""
import argparse
import itertools
from pathlib import Path

from benchmarks.layers import GROUPS, LAYERS, MODELS
from benchmarks.metrics import case
from decode.selective import selection

STACK = ('qkv', 'o', 'gate_up', 'down')


def cases(ks, heights):
    for k in ks:
        for variants in itertools.combinations('1234', k-1):
            slots = '0'+''.join(variants)
            for h in heights:
                if h in ('base', 'variants'):
                    if k == 1:
                        continue  # Unequal heights require at least two models.
                    high, low = ('8', '1') if h == 'base' else ('1', '8')
                    h = ','.join([high]+[low]*(k-1))
                yield slots+':'+h


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=Path('build'))
    parser.add_argument('--cache', type=Path, default=Path('weights'))
    parser.add_argument('--manifest', type=Path, default=Path('slices.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--families', nargs='+', choices=MODELS, default=list(LAYERS))
    parser.add_argument('--k', type=int, choices=range(1, 6), nargs='+', default=[2])
    parser.add_argument('--rows', nargs='+', default=['1', '2', '4', '8', 'base', 'variants'])
    parser.add_argument('--cases', nargs='+', help='Explicit grid, overrides --k and --rows')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--projections', choices=GROUPS, nargs='+', default=list(GROUPS))
    mode.add_argument('--stack', action='store_true', help='Capture four independent projections in one graph')
    parser.add_argument('--rotate', action='store_true', help='Cycle middle, first and last layers')
    parser.add_argument('--controls', action='store_true', help='Add independent Direct12 and, for K=5, fixed Joint')
    parser.add_argument('--counters', action='store_true', help='NVTX-labelled invocations instead of events')
    parser.add_argument('--app-replay', action='store_true',
                        help='Allow Nsight Compute to repeat this profiling command in the same directory')
    parser.add_argument('--seeds', type=int, nargs='+', default=[8201])
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--samples', type=int, default=101)
    opt = parser.parse_args(argv)
    if opt.app_replay and not opt.counters:
        parser.error('Only a profiling run can use --app-replay')
    if min(opt.warmup, opt.samples) < 1 or (opt.counters and len(opt.seeds) != 1):
        parser.error('Need positive sample counts and one seed per profiler invocation')
    opt.cases = opt.cases or list(cases(opt.k, opt.rows))
    if not opt.cases:
        parser.error('No matching cases. For K=1 use numeric row counts.')
    for seq in (opt.cases, opt.families, opt.projections, opt.seeds):
        if len(set(seq)) != len(seq):
            parser.error('Duplicate case, family, projection or seed')
    for request in opt.cases:
        selection(*case(request))
    opt.label = 0
    return opt
