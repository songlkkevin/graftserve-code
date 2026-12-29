"""Compare packed C with a fixed signed ULP code and one BF16 escape symbol."""

import csv
import gzip
import sys
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[3] / "results"
OUT = RESULTS / "qscale"
WIDTHS = range(4, 8)


def costs(size, depth):
    folder = RESULTS / "q8_survey" if size == 8 else OUT / str(size)
    paths = (
        [OUT / "c_8b_s01.csv", OUT / "c_8b_s02_s10.csv"]
        if size == 8
        else [folder / "matrices.csv"]
    )
    elements, packed = Counter(), Counter()
    seen = set()
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                name = row["model"]
                if size == 32 and name == "s08":  # All NaN.
                    continue
                key = name, int(row["layer"]), row["group"]
                if key in seen:
                    raise ValueError((path, key))
                seen.add(key)
                elements[name] += int(row["elements"])
                packed[name] += int(row["bytes" if size == 8 else "delta_bytes"])

    names = [f"s{i:02}" for i in range(1, 11) if (size, i) != (32, 8)]
    if size == 32:
        names.append("s11")
    expected = {
        (m, i, g)
        for m in names
        for i in range(depth)
        for g in ("qkv", "o", "gate_up", "down")
    }
    if seen != expected:
        raise ValueError((size, seen ^ expected))

    # Magnitude bit lengths 0 .. b-1 fit the signed range ±(2**(b-1)-1).
    hist = {m: Counter() for m in names}
    with gzip.open(folder / "ulp_hist.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            hist[row["model"]][int(row["abs_ulp"]).bit_length()] += int(row["count"])
    data = {}
    for m, counts in hist.items():
        n = elements[m]
        if sum(counts.values()) != n or n % 512:
            raise ValueError((size, m, n))
        r = Counter(elements=n, c_bytes=packed[m])
        for b in WIDTHS:
            escapes = sum(v for k, v in counts.items() if k >= b)
            r[f"escapes{b}"] = escapes
            r[f"fixed{b}_bytes"] = n * b // 8 + 2 * escapes
        r["per_model_bytes"] = min(r[f"fixed{b}_bytes"] for b in WIDTHS)
        data[m] = r
    return data


def report(size, data):
    original = [m for m in data if m != "s11"]
    groups = {"original_valid": original}
    if size in (8, 32):
        omit = "s01" if size == 8 else "s09"
        groups[f"original_without_{omit}"] = [m for m in original if m != omit]
    if size == 32:
        groups["valid_plus_s11"] = list(data)
    groups.update({m: [m] for m in data})
    for group, members in groups.items():
        total = Counter()
        for m in members:
            total.update(data[m])
        n = total["elements"]
        row = dict(size=size, group=group, models=len(members), elements=n)
        methods = ["c", *(f"fixed{b}" for b in WIDTHS), "per_model"]
        for method in methods:
            length = total[method + "_bytes"]
            row[method + "_bpw"] = round(8 * length / n, 8)
            row[method + "_x"] = round(2 * n / length, 8)
            row[method + "_pct_bf16"] = round(50 * length / n, 8)
        row["best_fixed_bits"] = min(WIDTHS, key=lambda b: total[f"fixed{b}_bytes"])
        row["c_bytes"] = total["c_bytes"]
        for b in WIDTHS:
            row[f"escapes{b}"] = total[f"escapes{b}"]
        yield row


if __name__ == "__main__":
    rows = []
    for size, depth in ((8, 36), (14, 40), (32, 64)):
        rows.extend(report(size, costs(size, depth)))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["models"] == 1))
