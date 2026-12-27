"""Audit lossless 8/9-bit C packets and interleaved U8S on all nine fine-tunes."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from delta import Codec
from flat import Flat, NoFit, tag
from survey_io import GROUPS, mat, tensors
from words import unzip_tags, zip_tags


def sha(v):
    return hashlib.sha256(v).hexdigest()


def original_hash(data, width, elements):
    """Undo lane interleaving and restore the old flat magic for an independent check."""
    z = data.copy()
    z[:4].view("<u4")[0] = 0x31464641
    start = 128 + (16 << (width - 1))
    ids = z[start : start + elements // 2].reshape(-1, 32, 2, 4)
    ids[:] = ids.transpose(0, 2, 1, 3).reshape(ids.shape).copy()
    return sha(z)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument("--flat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    u8 = Codec(args.codec)
    flat = Flat(args.flat)
    base = tensors("base")

    def scan(key):
        i, g = key
        a, b = mat(base, i, g), mat(target, i, g)
        v = u8.pack(a, b, "u8s")
        z = zip_tags(v, a.size)
        if not np.array_equal(v, unzip_tags(z, a.size)) or not np.array_equal(
            u8.unpack(a, v), b
        ):
            raise ValueError(("U8S", model, i, g))
        row = [model, i, g, a.size, len(v), sha(v), sha(z)]
        del v, z
        try:
            data, stats = flat.pack(a, b, 0)
        except NoFit:
            return [*row, 0, 0, "", "", 0, 0, 0, 0]
        w = int(stats[0])
        if tag(stats) not in (2, 12) or not np.array_equal(flat.unpack(a, data), b):
            raise ValueError(("C paired", model, i, g))
        return [
            *row,
            w,
            len(data),
            sha(data),
            original_hash(data, w, a.size),
            *stats[1:5],
        ]

    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.out.open("x") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            ["model", "layer", "group", "elements", "bytes16", "hash16", "hash17", "width", "bytes_c", "hash_c", "flat_hash", "shorts", "raw", "max_raw", "max_short"]
        )
        for j in (2, 3, 7, 4, 5, 6, 8, 9, 10):
            model = f"s{j:02}"
            target = tensors(model)
            rows = list(pool.map(scan, [(i, g) for i in range(36) for g in GROUPS]))
            wr.writerows(rows)
            f.flush()
            print(
                model,
                sum(1 for r in rows if r[7] == 8),
                sum(1 for r in rows if r[7] == 9),
                flush=True,
            )


if __name__ == "__main__":
    main()
