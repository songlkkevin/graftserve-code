"""Check all paired C and U8S bytes, then choose one resident stream per matrix."""

import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path

from budget import GROUPS, MODELS, SAMPLE
from report_roots import SHAPES


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def table(path, base=False):
    rows = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            i, g = int(row["layer"]), row["group"]
            k = (i, g) if base else (row["model"], i, g)
            check(k not in rows, "duplicate matrix", k)
            n, d = SHAPES[g]
            check(int(row["elements"]) == n * d, "shape", k)
            rows[k] = row
    return rows


def digest(x):
    return len(x) == 64 and bytes.fromhex(x).hex() == x


def align(x):
    return (x + 127) // 128 * 128


def decode_rows(path, roots, native):
    """Independently cross-check bytes, maximum patch counts and pre-interleave hashes."""
    rows = table(path / "direct12/paired.csv")
    ref = table(path / "direct12/compact.csv")
    keys = set(product(MODELS, range(36), GROUPS))
    check(
        roots.keys() == set(product(range(36), GROUPS))
        and native.keys() == rows.keys() == ref.keys() == keys,
        "coverage",
    )
    for k, r in rows.items():
        a, b, f = roots[k[1:]], native[k], ref[k]
        check(
            all(r[n] == b[n] for n in ("elements", "bytes16", "hash16"))
            and digest(r["hash17"])
            and b.get("hash17", r["hash17"]) == r["hash17"],
            "u8s",
            k,
        )
        w, sz, short, raw, mr, ms = map(
            int,
            (
                r[n]
                for n in ("width", "bytes_c", "shorts", "raw", "max_raw", "max_short")
            ),
        )
        check(w in (0, 8, 9), "bad width", k)
        if w:
            n = int(r["elements"])
            count = n // 512
            fixed = 128 + (16 << (w - 1)) + n * w // 16 + count * 4 + 256 + 512
            # Pivots are rounded to words independently for each packet.
            lo = align(fixed + 4 * raw + 4 * ((short + 1) // 2))
            hi = align(fixed + 4 * raw + 2 * short + 2 * min(short, count))
            check(
                lo <= sz <= hi
                and sz % 128 == 0
                and sz < int(r["bytes16"])
                and 0 <= mr <= 32
                and 0 <= ms <= 64
                and mr <= raw <= mr * count
                and ms <= short <= ms * count
                and digest(r["hash_c"])
                and digest(r["flat_hash"]),
                "bad C packet counts",
                k,
            )
        else:
            check(
                not any((sz, short, raw, mr, ms, r["hash_c"], r["flat_hash"])),
                "nonempty overflow",
                k,
            )
        if f["cap"] == "64" and f["raw_limit"] == "32":
            check(w and w <= int(f["width"]), "missed viable width", k)
            if int(f["width"]) == w:
                check(
                    r["flat_hash"] == f["sha256"]
                    and sz == int(f["size"])
                    and all(
                        r[h] == f[h] for h in ("shorts", "raw", "max_raw", "max_short")
                    ),
                    "independent restore",
                    k,
                )
        if int(a["mode"]) == 2 and w == 9:
            w = 0
        r["tag"] = 16 + 4 * (w - 8) if w else 8
        r["fmt"] = f"paired{w}" if w else "zip"
        r["bytes"] = sz if w else int(r["bytes16"])
        r["delta_hash"] = r["hash_c"] if w else r["hash17"]
    return rows


def summarize(path, out):
    roots = table(path / "direct12/cyclic.csv", True)
    raw = table(path / "multi/half_bytes.csv")
    for k, r in table(path / "direct12/word_tags.csv").items():
        raw[k]["hash17"] = r["hash17"]
    rows = decode_rows(path, roots, raw)
    with out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["model", "matrices", "elements", "paired8", "paired9", "zip", "bytes", "bpw", "sample_bpw", "layers_lt_6_5", "max_layer_bpw"]
        )
        for model in (*MODELS, "all"):
            keys = [k for k in rows if model == "all" or k[0] == model]
            parts = Counter(rows[k]["fmt"] for k in keys)

            def totals(subset, data=rows):
                size = sum(data[k]["bytes"] for k in subset)
                n = sum(int(data[k]["elements"]) for k in subset)
                return n, size, 8 * size / n

            n, size, bpw = totals(keys)
            sample = totals([k for k in keys if k[1] in SAMPLE])[2]
            rates = [
                totals([(m, i, g) for g in GROUPS])[2]
                for m, i in sorted({k[:2] for k in keys})
            ]
            w.writerow(
                [
                    model,
                    len(keys),
                    n,
                    parts["paired8"],
                    parts["paired9"],
                    parts["zip"],
                    size,
                    f"{bpw:.8f}",
                    f"{sample:.8f}",
                    sum(x < 6.5 for x in rates),
                    f"{max(rates):.8f}",
                ]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    summarize(**vars(p.parse_args()))
