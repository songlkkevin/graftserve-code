"""Validate the full CPU survey and combine exact sizes with the original C fallback."""

import argparse
import csv
import re
from pathlib import Path

from mapped_format import mapped_code

SIZES = {
    "qkv": 6144 * 4096,
    "o": 4096**2,
    "gate_up": 24576 * 4096,
    "down": 4096 * 12288,
}
ALL = tuple(f"s{i:02d}" for i in range(2, 11))
SETS = {
    "ordinary": ("s02", "s04", "s06", "s07"),
    "pressure": ("s02", "s03", "s07", "s09"),
    "holdout": ("s04", "s05", "s08", "s10"),
    "all": ALL,
    **{m: (m,) for m in ALL},
}


def read_manifest(path):
    result = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = row["model"], int(row["layer"]), row["group"]
            if key in result or int(row["elements"]) != SIZES.get(key[2]):
                raise ValueError(("duplicate or invalid matrix", key))
            result[key] = row
    expected = {(m, l, g) for m in ALL for l in range(36) for g in SIZES}
    if set(result) != expected:
        raise ValueError(
            ("incomplete 9 x 36 x 4 manifest", path, set(result) ^ expected)
        )
    return result


def validate(row):
    n = int(row["elements"])
    packets = n // 512
    size, width, ns, nr, mr, ms, cap, limit, common = (
        int(row[key])
        for key in [
            "bytes_c",
            "width",
            "shorts",
            "raw",
            "max_raw",
            "max_short",
            "cap",
            "limit",
            "common",
        ]
    )
    if not size:
        if row["hash_c"] or any((width, ns, nr, mr, ms, cap, limit, common)):
            raise ValueError(("unexpected data on NoFit", row))
        return 0
    code = mapped_code((width, ns, nr, mr, ms, cap, limit, common))
    if not (
        nr <= mr * packets
        and ns <= ms * packets
        and re.fullmatch(r"[0-9a-f]{64}", row["hash_c"])
    ):
        raise ValueError(("invalid C header or counts", row))
    # Each packet pads its signed pairs to 4 bytes. Only aggregate counts are saved.
    lo = (
        128
        + (16 << (width - 1))
        + (width * n // 16)
        + 4 * packets
        + (256 if limit == 32 else 384)
        + 2 * ns
        + 4 * nr
        + 512
    )
    if size % 128 or not lo <= size <= lo + 2 * min(ns, packets) + 127:
        raise ValueError(("invalid C size", row))
    return code


def join(mapped, bounds):
    results = {}
    for key, r in mapped.items():
        code = validate(r)
        b = bounds[key]
        if (
            b["codec"] != "c"
            or int(b["bytes"]) <= 0
            or int(b["bytes"]) % 128
            or not re.fullmatch(r"[0-9a-f]{64}", b["sha256"])
        ):
            raise ValueError(("invalid native C record", key))
        results[key] = (code, int(r["bytes_c"]) or int(b["bytes"]), int(b["bytes"]))
    return results


def rates(records):
    for name, models in SETS.items():
        active = [k for k in records if k[0] in models]
        n = sum(SIZES[k[2]] for k in active)
        native = sum(records[k][2] for k in active)
        used = sum(records[k][1] for k in active)
        fits = sum(int(bool(records[k][0])) for k in active)
        yield {
            "cohort": name,
            "models": " ".join(models),
            "matrices": len(active),
            "mapped": fits,
            "native": len(active) - fits,
            "elements": n,
            "original_bytes": native,
            "selected_bytes": used,
            "original_bpw": f"{native * 8 / n:.6f}",
            "selected_bpw": f"{used * 8 / n:.6f}",
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("bounds", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    rows = list(rates(join(read_manifest(args.manifest), read_manifest(args.bounds))))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
