"""Repack the 9 x 36 x 4 Qwen3-8B matrices, recording exact packet sizes and hashes."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE / x) for x in ("pair_delta", "q8_survey")]
from flat import NoFit
from mapped import Mapped, mapped_code
from survey_io import mat, tensors


def compute(spec, *, model, codec, root, tuned):
    layer, group = spec
    a, b = mat(root, layer, group), mat(tuned, layer, group)
    fields = [model, layer, group, a.size]
    try:
        data, stats = codec.pack(a, b)
    except NoFit:
        return fields + [0, ""] + [0] * 8
    mapped_code(stats)
    if not np.array_equal(codec.unpack(a, data), b):
        raise RuntimeError(("round trip", model, layer, group))
    return fields + [data.size, hashlib.sha256(data).hexdigest(), *stats]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = tensors("base")
    codec = Mapped(args.library)
    tasks = [(l, g) for l in range(36) for g in ("qkv", "o", "gate_up", "down")]
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        open(args.output, "x", newline="") as out,
    ):
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            (
                "model layer group elements bytes_c hash_c width shorts raw "
                "max_raw max_short cap limit common"
            ).split()
        )
        for model in "s02 s04 s06 s07 s05 s08 s10 s03 s09".split():
            step = partial(
                compute, model=model, codec=codec, root=root, tuned=tensors(model)
            )
            rows = list(pool.map(step, tasks))
            w.writerows(rows)
            out.flush()
            print(model, len(rows), sum(int(t[6] > 0) for t in rows), flush=True)


if __name__ == "__main__":
    main()
