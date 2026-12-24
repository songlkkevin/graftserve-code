"""CLI for the fixed four-variant layout and the optional ZipServ baseline."""
import argparse
import os
from pathlib import Path

from decode.full import plan
from benchmarks.layers import GROUPS, LAYERS, MODELS, expected_shapes, projection_shape
from benchmarks.metrics import case


def bench_options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('slices.json'))
    p.add_argument('--cache', type=Path, default=Path('weights'))
    p.add_argument('--build', type=Path, default=Path('build'))
    p.add_argument('--out', type=Path, default=Path(os.getenv('GRAFTSERVE_RESULTS', '.')) / 'decode.jsonl')
    p.add_argument('--family', default='qwen3', choices=MODELS)
    layers = p.add_mutually_exclusive_group()
    layers.add_argument('--layer', type=int)
    layers.add_argument('--rotate', action='store_true', help='Alternate layers before every graph')
    p.add_argument('--projection', choices=GROUPS, default='gate_up')
    p.add_argument('--cases', nargs='+', help='Model IDs and rows, e.g. 1234:1 or 01234:8,1,1,1,1')
    p.add_argument('--controls', action='store_true', help='Include independent Direct12 with Joint')
    p.add_argument('--zip-splits', type=int, nargs='+', default=[8])
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--samples', type=int, default=31)
    p.add_argument('--seed', type=int, default=1221)
    p.add_argument('--counters', action='store_true', help='Emit NVTX ranges instead of timings')
    p.add_argument('--workers', type=int, default=4, help='ZipServ CPU packing workers')
    # The previous Joint command line is also stored in archived metadata.
    p.add_argument('--joint', action='store_true', help='Run Joint (default)')
    p.add_argument('--root', choices=['r12'])
    p.add_argument('--methods', choices=['u8s', 'zip'], nargs=1, default=['u8s'])
    p.add_argument('--order', type=int, choices=(0, 1), default=1)
    args = p.parse_args(argv)
    if args.methods == ['zip'] and (args.joint or args.root or args.controls or args.rotate):
        p.error('Use ZipServ in a separate process for each projection and layer')
    args.joint = args.methods == ['u8s']
    if args.layer is None:
        args.layer = LAYERS[args.family][0]
    args.cases = args.cases or ['01234:1' if args.joint else '1234:1']
    if min(args.warmup, args.samples, args.workers, *args.zip_splits) < 1:
        p.error('Sample counts, worker count and splits must be positive')
    if len(set(args.cases)) != len(args.cases) or len(set(args.zip_splits)) != len(args.zip_splits):
        p.error('Duplicate case or split')
    try:
        n, d = projection_shape(expected_shapes(args.family), args.layer, args.projection)
        for request in args.cases:
            ids, rows = case(request)
            if args.joint:
                plan(n, ids, rows, d)
            elif any(d % (64 * s) for s in args.zip_splits):
                p.error('ZipServ requires an integral number of 64-column tiles per split')
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    return args
