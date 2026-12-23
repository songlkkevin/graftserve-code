"""Compare the first and last equal-length windows of long CUDA event series."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from joint_report import reference_data
from subset_report import load


def windows(group, width):
    ref, op = group['cublas'], group['subset']
    if not 0 < 2*width <= len(ref['us']) == len(op['us']):
        raise ValueError('Need two disjoint windows of the same size')
    ratio = op['q']/op['q_ref']
    c0, c1 = median(ref['us'][:width]), median(ref['us'][-width:])
    t0, t1 = median(op['us'][:width]), median(op['us'][-width:])
    return c1/c0-1, t1/t0-1, ratio*c0/t0, ratio*c1/t1


def report(raw, reference, width):
    by_family = defaultdict(list)
    for group in load(raw, reference_data(reference)):
        row = windows(group, width)
        by_family['all'].append(row)
        by_family[group['subset']['family']].append(row)
    for family, group in by_family.items():
        c, t, first, last = zip(*group)
        print(f'{family} n={len(group)} cuBLAS P50 change={median(c):+.2%}, '
              f'subset P50 change={median(t):+.2%}, '
              f'median eta={median(first):.2%} -> {median(last):.2%}, '
              f'passes={sum(x >= .95 for x in first)} -> {sum(x >= .95 for x in last)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--width', type=int, default=101)
    args = parser.parse_args()
    report(args.raw, args.reference, args.width)
