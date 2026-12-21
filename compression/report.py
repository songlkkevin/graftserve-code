"""Validate the complete rate table and compare legal single-root delta layouts."""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import mean

from benchmark import METHODS, MODELS, expected_shapes


def read_rates(path):
    rates = {family: {} for family in MODELS}
    columns = [f"{s}_{m}_bpw" for s in ("whole", "linear") for m in METHODS]
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["family", "reference", "target", *columns]:
            raise ValueError("Unexpected rate columns")
        for row in rows:
            family = row["family"]
            pair = row["reference"], row["target"]
            if family not in rates or pair in rates[family] or None in row:
                raise ValueError(f"Unknown family, duplicate or malformed pair: {family}, {pair}")
            values = {key: float(row[key]) for key in columns}
            if not all(math.isfinite(x) and x > 0 for x in values.values()):
                raise ValueError(f"Invalid bpw: {pair}")
            rates[family][pair] = values
    for family, models in MODELS.items():
        if set(rates[family]) != set(itertools.permutations(models, 2)):
            raise ValueError(f"Expected every directed pair exactly once: {family}")
        for (a, b), values in rates[family].items():
            for scope in ("whole", "linear"):
                key = f"{scope}_bitx_ans_bpw"
                if values[key] != rates[family][b, a][key]:
                    raise ValueError(f"Asymmetric BitX XOR: {a}, {b}")
    return rates


def layouts(nodes):
    """Enumerate rooted directed trees on five models. Exclude cycles and self edges."""
    for root in nodes:
        children = [c for c in nodes if c != root]
        candidates = [[p for p in nodes if p != c] for c in children]
        for parents in itertools.product(*candidates):
            edges = tuple(zip(parents, children))
            reached = {root}
            for _ in children:
                reached |= {b for a, b in edges if a in reached}
            if len(reached) != len(nodes):
                continue
            degree = len(set(parents))
            kind = "star" if degree == 1 else "chain" if degree == len(children) else "branch"
            yield kind, root, edges


def best_layouts(nodes, costs):
    # Compare delta bytes only. All BF16 roots in a family have the same size.
    best = {}
    for kind, root, edges in layouts(nodes):
        candidate = sum(costs[e] for e in edges), root, edges
        if kind not in best or candidate < best[kind]:
            best[kind] = candidate
    return best


def two_hop_costs(nodes, costs):
    # Positive for every triple implies any longer path can also be shortened.
    return [costs[a, b] + costs[b, c] - costs[a, c]
            for a, b, c in itertools.permutations(nodes, 3)]


def report(family, rows):
    n = sum(math.prod(s) for s in expected_shapes(family).values())
    print(f"{family}  ({len(rows)} directed pairs, {n:,} weights)")
    for scope in ("whole", "linear"):
        a, c, b = [[r[f"{scope}_{m}_bpw"] for r in rows.values()] for m in METHODS]
        print(f"  {scope} mean bpw: T2+ANS {mean(a):.6f}, T2+C4 {mean(c):.6f}, BitX+ANS {mean(b):.6f}")
        for label, values in (("T2+ANS", a), ("T2+C4", c)):
            wins = sum(x < y for x, y in zip(values, b))
            print(f"    {label} vs BitX+ANS: {wins} smaller, {1-mean(values)/mean(b):+.3%} savings")
    for method in METHODS:
        costs = {p: round(r[f"whole_{method}_bpw"] * n / 8) for p, r in rows.items()}
        best = best_layouts(MODELS[family], costs)
        extra = two_hop_costs(MODELS[family], costs)
        print(f"  {method}: direct smaller in {sum(x > 0 for x in extra)}/{len(extra)} triples,"
              f" minimum two-hop overhead {min(extra):,} B")
        print(f"  {method} (sum of four deltas, excluding root)")
        for kind in ("star", "branch", "chain"):
            cost, root, edges = best[kind]
            paths = ", ".join(f"{a}->{b}" for a, b in edges)
            print(f"    {kind:6s} {cost:,} B  {1-cost/best['star'][0]:+.4%} vs star  {root}  {paths}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    for family, rows in read_rates(parser.parse_args().csv).items():
        report(family, rows)
