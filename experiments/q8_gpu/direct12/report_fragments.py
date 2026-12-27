"""Recompute event statistics and compare both encoded inputs with CPU audits."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median, quantiles

from budget import GROUPS, MODELS, SAMPLE
from report import MODES, REQUESTS, aggregate
from report_roots import SHAPES, save

ROOT = Path(__file__).resolve().parents[4] / "results/q8_gpu"
SEEDS = 27119, 89333
ORDER = "gate_up", "down", "qkv", "o"


def require(condition, *why):
    if not condition:
        raise ValueError(why)


def cpu_audits(layout="tiles"):
    source = "fragments" if layout == "tiles" else layout
    if layout == "compact":
        source = "cyclic"
    with (ROOT / "direct12" / (source + ".csv")).open() as f:
        roots = {(int(r["layer"]), r["group"]): r for r in csv.DictReader(f)}
    with (ROOT / "multi/half_bytes.csv").open() as f:
        deltas = {
            (r["model"], int(r["layer"]), r["group"]): r for r in csv.DictReader(f)
        }
    require(len(roots) == 144 and len(deltas) == 1296, "incomplete CPU audits")
    if layout != "tiles":
        with (ROOT / "direct12/word_tags.csv").open() as f:
            for r in csv.DictReader(f):
                k = r["model"], int(r["layer"]), r["group"]
                require(
                    k in deltas
                    and "hash17" not in deltas[k]
                    and all(
                        deltas[k][n] == r[n] for n in ("hash16", "bytes16", "elements")
                    ),
                    k,
                )
                deltas[k]["hash17"] = r["hash17"]
        expected = {
            (m, i, g)
            for m in MODELS
            for i in (range(36) if m == "s02" else SAMPLE)
            for g in GROUPS
        }
        require(
            {k for k, v in deltas.items() if "hash17" in v} == expected,
            "incomplete interleaved tag audit",
        )
    if layout == "compact":
        from report_paired import decode_rows

        deltas = decode_rows(ROOT, roots, deltas)
    else:
        for row in deltas.values():
            interleaved = layout != "tiles"
            row["tag"] = 8 if interleaved else 0
            row["fmt"] = "zip" if interleaved else "u8s"
            row["bytes"] = int(row["bytes16"])
            row["delta_hash"] = row.get("hash17") if interleaved else row["hash16"]
    for row in roots.values():
        row["cyclic"] = layout in ("cyclic", "compact")
        row["kind"] = "mixed14" if layout == "mixed14" else "direct12"
    return roots, deltas


def verify(dir, models, full, roots, deltas):
    log = (dir / "run.log").read_text().splitlines()
    with (dir / "before.log").open() as f:
        (row,) = list(csv.reader(f, skipinitialspace=True))
    require(
        row[1] in log[0]
        and "H20" in row[2]
        and int(row[3]) < 300
        and int(row[4]) < 5
        and log[0].endswith(" 120803")
        and log[-1].startswith("DONE "),
        dir,
    )
    with (dir / "after.log").open() as f:
        (row2,) = list(csv.reader(f, skipinitialspace=True))
    require(row2[1] == row[1] and int(row2[3]) < 300, "different card", dir)
    layers = range(36) if full else SAMPLE
    grid = set()
    for model, i, req, seed, mode, method in itertools.product(
        models, layers, REQUESTS, SEEDS, MODES, ("c", "cublas")
    ):
        for group in ["span"] if full or seed != SEEDS[0] else ["span", *GROUPS]:
            grid.add((model, i, req, seed, mode, group, method))
    data = {}
    for path in sorted((dir / "run").glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                key = tuple(
                    r[k]
                    for k in (
                        "model",
                        "layer",
                        "req",
                        "seed",
                        "mode",
                        "group",
                        "method",
                    )
                )
                require(key in grid, "unexpected or duplicate", key)
                grid.remove(key)
                model, i, req, seed, _, g, method = key
                groups = GROUPS if g == "span" else [g]
                a = [roots[i, j] for j in groups]
                b = [deltas[model, i, j] for j in groups]

                def combined(seq, group=g):
                    return ",".join(map(str, seq)) if group == "span" else seq[0]

                base = sum(int(x["bytes"]) for x in a)
                delta = sum(x["bytes"] for x in b)
                size = sum(int(x["elements"]) for x in a)
                io = 2 * REQUESTS[req] * sum(sum(SHAPES[j]) for j in groups)
                qref = size * 4 + io
                is_c = method == "c"
                parts = [
                    6
                    if j == "down"
                    else 8
                    if j == "o" and x["cyclic"] and y["fmt"] == "zip"
                    else 4
                    if j != "gate_up" or int(x["mode"]) % 4 == 2
                    else 1
                    for x, y, j in zip(a, b, groups)
                ]
                check = {
                    "storage": a[0]["kind"],
                    "code": combined([int(x["mode"]) + y["tag"] for x, y in zip(a, b)]),
                    "fmt": combined([x["fmt"] for x in b]),
                    "schedule": combined([0] * len(groups)) if is_c else None,
                    "xseed": combined(
                        [seed + 101 * i + 100003 * ORDER.index(j) for j in groups]
                    ),
                    "base": base,
                    "delta": delta,
                    "qref": qref,
                    "q": base + delta + io if is_c else qref,
                    "root_sha256": combined([x["root_sha256"] for x in a]),
                    "stream_sha256": combined([x["sha256"] for x in a]),
                    "delta_sha256": combined([x["delta_hash"] for x in b]),
                }
                if is_c:
                    check["parts"] = combined(parts)
                require(r["n"] * r["d"] == size, "dimensions", key)
                for k, v in check.items():
                    require(r[k] == v, key, k, r[k], v)
                samples = r.pop("ns")
                require(
                    len(samples) == 71
                    and min(samples) > 0
                    and abs(median(samples) / 1000 - r["p50_us"]) <= 0.00051
                    and abs(
                        quantiles(samples, n=20, method="inclusive")[-1] / 1000
                        - r["p95_us"]
                    )
                    <= 0.00051
                    and 0 <= r["maxrel"] <= 0.004
                    and math.isfinite(r["maxabs"]),
                    "bad observation",
                    key,
                )
                data[key] = r
    require(not grid, "incomplete", len(grid), next(iter(grid), None))
    for key, r in data.items():
        ref = data[(*key[:-1], "cublas")]
        eta = ref["p50_us"] / r["p50_us"] * r["q"] / r["qref"]
        require(
            r["ref_us"] == ref["p50_us"]
            and abs(eta - r["eta"]) < 1e-6
            and r["target_sha256"] == ref["target_sha256"],
            "bad pairing",
            key,
        )
    print(dir, len(data), "verified", max(r["maxrel"] for r in data.values()))
    return (
        list(data.values()),
        row[1],
        ((dir / "sha256").read_bytes(), (dir / "host.sha").read_bytes()),
    )


def summarize(data, fields):
    groups = {}
    for r in data:
        if r["method"] != "c":
            continue
        k = tuple(r[f] for f in fields)
        groups.setdefault(k, []).append(r)
        if fields[0] == "model":
            groups.setdefault(("all", *k[1:]), []).append(r)
    for k, rows in sorted(groups.items()):
        record = dict(zip(fields, k))
        record.update(aggregate(rows, 0.95))
        record.update(
            pass95=sum(r["eta"] >= 0.95 for r in rows),
            min_eta=min(r["eta"] for r in rows),
            relative_bytes=sum(r["q"] for r in rows) / sum(r["qref"] for r in rows),
            max_relative_error=max(r["maxrel"] for r in rows),
        )
        yield record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--sets", nargs="+", default=["tune", "sample", "full"])
    p.add_argument(
        "--layout",
        choices=["tiles", "words", "mixed14", "cyclic", "compact"],
        default="tiles",
    )
    args = p.parse_args()
    roots, deltas = cpu_audits(args.layout)
    args.out.mkdir(exist_ok=True, parents=True)
    tuning = ["s02", "s03", "s07"]
    choices = {
        "tune": tuning,
        "sample": [x for x in MODELS if x not in tuning],
        "full": ["s02"],
    }
    checks = set()
    sampled = []
    require(
        len(set(args.sets)) == len(args.sets) and set(args.sets) <= choices.keys(),
        "invalid test split",
    )
    for name in args.sets:
        data, card, sig = verify(
            args.path / name, choices[name], name == "full", roots, deltas
        )
        checks.add((card, sig))
        require(len(checks) == 1, "different builds or cards")
        if name == "full":
            save(args.out / "layers.csv", list(summarize(data, ["layer", "mode"])))
            save(args.out / "full.csv", list(summarize(data, ["mode", "req"])))
            save(args.out / "full_total.csv", list(summarize(data, ["mode"])))
        else:
            sampled.extend(data)
    if sampled:
        save(
            args.out / "paired.csv",
            list(summarize(sampled, ["model", "mode", "group"])),
        )
        save(
            args.out / "requests.csv",
            list(summarize(sampled, ["mode", "group", "req"])),
        )


if __name__ == "__main__":
    main()
