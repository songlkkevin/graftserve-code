"""Audit raw one-pack BF16+C event records without CUDA or PyTorch."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from bench_multi import GROUPS, KIND_CODES, PAIR_BITS, requests, row_counts

SHAPES = {
    "qkv": (6144, 4096),
    "o": (4096, 4096),
    "gate_up": (24576, 4096),
    "down": (4096, 12288),
}
SEED_ORDER = ("gate_up", "down", "qkv", "o")
RESULTS = Path(__file__).resolve().parents[4] / "results" / "q8_gpu"


def validate(cond, *args):
    if not cond:
        raise ValueError(args)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_banks(path, args):
    info = json.loads(path.with_suffix(".bank.json").read_text())
    models = info["models"]
    validate(
        "H20" in info["device"] and len(set(models)) == len(models) == 4,
        "wrong bank",
        models,
    )
    validate(info["manifest"] == sha(args.manifest.read_bytes()), "mismatched weights")
    expected = json.loads(args.manifest.read_text())
    signatures = {}
    for f in ["sha256", "host.sha"]:
        with (path.parent / f).open() as h:
            for row in h:
                digest, name = row.split()
                signatures[Path(name).name] = digest
    for key, f in [
        ("lib", "gpu.so"),
        ("codec", "codec.so"),
        ("manifest", "cd12manifest.json"),
    ]:
        validate(signatures[f] == info[key], "file mismatch", f)
    for stage in ("before", "after"):
        with (path.parent / (stage + ".log")).open() as f:
            (card,) = [
                r for r in csv.reader(f, skipinitialspace=True) if r[1] == info["gpu"]
            ]
        validate(
            "H20" in card[2]
            and (stage == "after" or (int(card[3]) < 300 and int(card[4]) < 5)),
            stage,
        )
    log = path.with_suffix(".log").read_text().splitlines()
    validate(
        log[0].startswith(info["gpu"] + " ")
        and log[0].endswith(" " + str(info["cublas"]))
        and log[-1].endswith("/" + path.name)
        and log[-1].startswith("COMPLETE "),
        "unfinished",
        path,
    )
    if any(
        "--check-permutations" in s or "check_permutations=True" in s
        for s in log
        if s.startswith("args ")
    ):
        validate("ORDER_CHECKED" in log, "permutations were not validated", path)
    with args.bounds.open() as src:
        bounds = {
            (r["model"], int(r["layer"]), r["group"]): r for r in csv.DictReader(src)
        }
    validate(bool(info.get("direct12")) == args.direct12, "root layout")
    validate(bool(info.get("direct12_c")) == args.direct12_c, "C format")
    validate(bool(info.get("mapped_c")) == bool(args.mapped_c), "mapped C format")
    if args.mapped_c:
        from report_mapped import read_manifest
        from report_mapped import validate as validate_matrix

        validate(info["mapped_c"] == signatures.get("mapped.so"), "mapped C codec")
        records = read_manifest(args.mapped_c)
    if args.direct12:
        validate(
            info.get("packer") == signatures.get("pack.so") and info.get("packer"),
            "root packer",
        )
        with (RESULTS / "direct12/cyclic.csv").open() as src:
            bases = {(int(r["layer"]), r["group"]): r for r in csv.DictReader(src)}
        validate(len(bases) == 144, "Direct12 root audit missing")
        if args.u8s_slots:
            with (RESULTS / "direct12/paired.csv").open() as src:
                zipped = {
                    (r["model"], int(r["layer"]), r["group"]): r
                    for r in csv.DictReader(src)
                }
            validate(len(zipped) == 1296, "U8S audit missing")
    u8s = set(info.get("u8s_slots", []))
    validate(u8s == set(args.u8s_slots), "U8S selection", path)
    validate(info.get("zip_u8s", False) == args.zip_u8s, "U8S order", path)
    validate(bool(info.get("half")) == bool(args.half), "half path")
    validate(info.get("raw_first", False) == args.raw_first, "half preference")
    if args.half:
        validate(info["half"] == signatures.get("half.so"), "half codec")
    validate(bool(info.get("hot4")) == bool(args.hot4), "hot4 path")
    if args.hot4:
        candidates = KIND_CODES[args.kind]
        requested = candidates[0]
        libname = {
            30: "hot4.so",
            31: "hotlow.so",
            33: "hotlow.so",
            34: "hotshare.so",
            35: "hotshare.so",
            36: "pairbook.so",
            37: "pairbook.so",
        }[requested]
        if requested == 34:
            from hotshare import BOOK_HASH

            validate(
                info["book_sha"] == signatures.get("hotshare.bin") == BOOK_HASH,
                "wrong training table",
            )
        elif args.kind in PAIR_BITS:
            from pairbook import BOOK_HASH, PREFIX_HASH

            validate(
                info["book_sha"] == signatures.get("pairbook.bin") == BOOK_HASH,
                "wrong pair table",
            )
        else:
            validate(info.get("book_sha") is None, "unexpected training table")
        validate(
            info["hot4"] == signatures.get(libname)
            and info["if_smaller"] == args.if_smaller
            and info.get("kind", "b0") == args.kind,
            "hot tag codec",
        )
    else:
        validate(not args.if_smaller and args.kind == "b0", "no hot tag codec selected")
    validate(bool(info.get("nib")) == bool(args.nib), "quad path")
    if args.nib:
        validate(
            info["nib"] == signatures.get("nib.so") and args.quad == info.get("quad"),
            "quad codec",
        )
    if args.half or args.flat or args.nib or args.hot4:
        with (args.half or args.flat or args.nib or args.hot4).open() as src:
            audit = {
                (r["model"], int(r["layer"]), r["group"]): r
                for r in csv.DictReader(src)
            }
    if u8s or args.half or args.hot4:
        validate(info["native"] == signatures.get("native.so"), "native codec")
        with (RESULTS.parent / "q8_survey/pair_matrix.csv").open() as src:
            padded = {
                (r["model"], int(r["layer"]), r["group"]): int(r["u8s_padded_bytes"])
                for r in csv.DictReader(src)
            }
    banks = {}
    ranges = []
    for record in info["banks"]:
        i, g = record["layer"], record["group"]
        key = i, g
        n, d = SHAPES[g]
        validate(
            key not in banks
            and record["shape"] == [n, d]
            and record["codes"][0] == 0
            and record["sizes"][0]
            == (int(bases[key]["bytes"]) if args.direct12 else n * d * 2),
            "bad root",
            key,
        )
        if args.direct12:
            root = bases[key]
            validate(
                record["root_tag"] == 8 + int(root["mode"])
                and record["sha256"][0] == root["sha256"]
                and record["dense_sha256"][0] == root["root_sha256"],
                "mismatched Direct12 stream",
                key,
            )
        else:
            validate(not record.get("root_tag"), "unexpected packed root", key)
        for name in ("sizes", "addresses", "sha256", "codes", "dense_sha256"):
            validate(len(record[name]) == 5, key, name)
        for fp in [*record["sha256"], *record["dense_sha256"]]:
            validate(len(bytes.fromhex(fp)) == 32, "invalid digest", key)
        for addr, sz in zip(record["addresses"], record["sizes"]):
            validate(addr > 0 and addr % 16 == 0 and sz > 0, "unaligned address", key)
            ranges.append((addr, addr + sz))
        for slot, model in enumerate(models, 1):
            if args.hot4:
                f = audit[model, i, g]
                if requested == 34:
                    validate(
                        f["book34"] == info["book_sha"],
                        "mismatched shared lookup table",
                        key,
                        model,
                    )
                if args.kind in PAIR_BITS:
                    validate(
                        f["book36"] == PREFIX_HASH and f["book37"] == BOOK_HASH,
                        "wrong pair prefix",
                        key,
                        model,
                    )
                choices = (
                    (16,)
                    if slot in u8s
                    else ((16,) if args.if_smaller else ()) + candidates
                )
                code = min(choices, key=lambda c: (int(f[f"bytes{c}"]), c))
                validate(
                    int(f["elements"]) == n * d
                    and int(f["bytes16"]) == padded[model, i, g]
                    and record["codes"][slot] == code
                    and record["sizes"][slot] == int(f[f"bytes{code}"])
                    and record["sha256"][slot] == f[f"hash{code}"],
                    "hot4 or U8S payload",
                    key,
                    model,
                )
                continue
            if args.nib and slot not in u8s:
                f = audit[model, i, g]
                code = args.quad
                if code in (38, 39, 40):
                    from quad import BOOKS

                    validate(f[f"book{code}"] == BOOKS[code], "wrong quad dictionary")
                validate(
                    int(f["elements"]) == n * d
                    and record["codes"][slot] == code
                    and record["sizes"][slot] == int(f[f"bytes{code}"])
                    and record["sha256"][slot] == f[f"hash{code}"],
                    "quad stream",
                    key,
                    model,
                )
                continue
            if args.flat:
                f = audit[model, i, g]
                validate(
                    int(f["cap"]) == 64
                    and int(f["raw_limit"]) == 32
                    and record["codes"][slot] == 202 + 10 * (int(f["width"]) == 9)
                    and int(f["size"]) == record["sizes"][slot]
                    and f["sha256"] == record["sha256"][slot],
                    "flat payload",
                    key,
                    model,
                )
                continue
            if args.half:
                f = audit[model, i, g]
                candidates = (
                    ([18, 19, 16] if args.raw_first else [19, 16])
                    if slot not in u8s
                    else [16]
                )
                code = next(z for z in candidates if int(f[f"bytes{z}"]))
                validate(
                    int(f["elements"]) == n * d
                    and int(f["bytes16"]) == padded[model, i, g]
                    and record["codes"][slot] == code
                    and record["sizes"][slot] == int(f[f"bytes{code}"])
                    and record["sha256"][slot] == f[f"hash{code}"],
                    "half or byte payload",
                    key,
                    model,
                )
                continue
            if slot in u8s:
                if args.direct12:
                    audit_row = zipped[model, i, g]
                    validate(
                        record["sha256"][slot] == audit_row["hash17"]
                        and int(audit_row["bytes16"]) == padded[model, i, g],
                        "mismatched paired U8S",
                        key,
                        model,
                    )
                validate(
                    record["codes"][slot] == (17 if args.zip_u8s else 16)
                    and record["sizes"][slot] == padded[model, i, g],
                    "unexpected U8S bytes",
                    key,
                    model,
                )
                continue
            if args.mapped_c:
                f = records[model, i, g]
                code = validate_matrix(f)
                if code:
                    validate(
                        record["codes"][slot] == code
                        and record["sizes"][slot] == int(f["bytes_c"])
                        and record["sha256"][slot] == f["hash_c"],
                        "mapped C payload",
                        key,
                        model,
                    )
                    continue
            r = bounds[model, i, g]
            width = int(r["tag"])
            long = int(r["stat3"]) or int(r["stat5"])
            maxshort = int(r["stat7"])
            code = width | (
                0
                if long
                else 128
                if maxshort <= 64
                else 160
                if width == 9 and maxshort <= 96
                else 64
            )
            _, size, digest = expected[f"{model}.{i}.{g}"]
            validate(
                record["codes"][slot] == code
                and record["sizes"][slot] == size == int(r["bytes"])
                and record["sha256"][slot] == digest == r["sha256"],
                "unexpected C bytes",
                key,
                model,
            )
        banks[key] = record
    ranges.sort()
    validate(
        all(ranges[i - 1][1] <= ranges[i][0] for i in range(1, len(ranges))),
        "overlapping buffers",
    )
    validate(
        set(banks) == set(itertools.product(args.layers, args.groups)),
        "missing layer or group",
    )
    return models, banks


def audit(path, args):
    models, banks = verify_banks(path, args)
    cases = requests(args.cases)
    grid = set()
    for i, ids, req, seed, mode, tag in itertools.product(
        args.layers,
        cases,
        args.rows,
        args.seeds,
        ("direct", "graph"),
        [None, *args.tags],
    ):
        groups = []
        if not args.span_only and (
            args.isolated_only or seed == args.seeds[0] or args.groups != list(GROUPS)
        ):
            groups += args.groups
        if not args.isolated_only and args.groups == list(GROUPS):
            groups.append("span")
        for g in groups:
            grid.add((i, ids, req, seed, mode, g, tag))
    data = {}
    for line in path.open():
        r = json.loads(line)
        key = tuple(
            r[x] for x in ("layer", "ids", "req", "seed", "mode", "group", "schedule")
        )
        validate(key in grid, "duplicate or unexpected", key)
        grid.remove(key)
        i, ids, req, seed, _, group, tag = key
        rows = row_counts(req, len(ids))
        variant_ids = [int(s) for s in ids if s != "0"]
        validate(
            r["method"] == ("cublas" if tag is None else "c")
            and r["storage"] == ("direct12" if args.direct12 else "bf16")
            and r["models"] == models
            and r["k"] == len(ids)
            and r["active_base"] == ("0" in ids)
            and r["variants"] == len(variant_ids)
            and r["rows"] == rows,
            "request",
            key,
        )
        checks = dict.fromkeys(["base", "delta", "resident", "io", "qref"], 0)
        groups = GROUPS if group == "span" else (group,)
        xseed = []
        count = 0
        special = False
        for g in groups:
            bank = banks[i, g]
            sizes = bank["sizes"]
            n, d = bank["shape"]
            xseed.append(seed + 100003 * SEED_ORDER.index(g) + 101 * i)
            count += n * d
            checks["base"] += sizes[0]
            checks["delta"] += sum(sizes[j] for j in variant_ids)
            checks["resident"] += sum(sizes)
            checks["io"] += 2 * sum(rows) * (n + d)
            checks["qref"] += 2 * len(ids) * n * d
            special |= any(bank["codes"][j] in (8, 9) for j in variant_ids)
        if args.direct12 and tag is not None:
            from subset_plan import reference

            height = 1 << (max(rows) - 1).bit_length()
            descriptions = [
                reference(
                    SHAPES[g],
                    banks[i, g]["root_tag"] - 8,
                    int("0" in ids),
                    len(variant_ids),
                    height,
                    context_c=args.direct12_c,
                    codes=tuple(banks[i, g]["codes"][j] for j in variant_ids)
                    if args.mapped_c
                    else (),
                )
                for g in groups
            ]
            for name, values in zip(("parts", "kind", "shared"), zip(*descriptions)):
                validate(
                    r[name] == (list(values) if group == "span" else values[0]),
                    "invalid plan",
                    name,
                    key,
                )
            validate(
                r["scratch"]
                == sum(
                    z[0] * len(ids) * height * SHAPES[g][0] * 4
                    for g, z in zip(groups, descriptions)
                    if z[1] == 2
                ),
                "invalid scratch",
                key,
            )
        checks["qref"] += checks["io"]
        checks["q"] = (
            checks["qref"]
            if tag is None
            else checks["base"] + checks["delta"] + checks["io"]
        )
        validate(
            all(r[k] == v for k, v in checks.items())
            and r["n"] * r["d"] == count
            and r["xseed"] == (xseed if group == "span" else xseed[0]),
            "unpaired bytes or input",
            key,
            checks,
        )
        samples = r.pop("ns")
        p50 = statistics.median(samples) / 1000
        p95 = sorted(samples)
        ix = (len(p95) - 1) * 0.95
        p95 = (
            p95[int(ix)] + (ix - int(ix)) * (p95[math.ceil(ix)] - p95[int(ix)])
        ) / 1000
        validate(
            0 <= r["maxrel"] <= 0.004
            and math.isfinite(r["maxabs"])
            and len(samples) == args.samples
            and min(samples) > 0
            and abs(p50 - r["p50_us"]) < 0.00051
            and abs(p95 - r["p95_us"]) < 0.00051,
            "invalid measurement",
            key,
        )
        r["special"] = special
        data[key] = r
    validate(not grid, "missing", len(grid), next(iter(grid), None))
    for key, r in data.items():
        ref = data[(*key[:-1], None)]["p50_us"]
        eta = ref / r["p50_us"] * r["q"] / r["qref"]
        validate(
            ref == r["ref_us"] and abs(eta - r["eta"]) < 1e-6, "bad reference", key
        )
    print(
        path,
        len(data),
        "verified",
        models,
        "max relative error",
        max(r["maxrel"] for r in data.values()),
    )
    return [r for r in data.values() if r["method"] == "c"]


def summarize(rows):
    def total(k):
        return sum(r[k] for r in rows)

    q, qref, cu, t = map(total, ("q", "qref", "ref_us", "p50_us"))
    n = len(rows)
    speed = cu / t
    return {
        "cases": n,
        "cu_us": cu / n,
        "fused_us": t / n,
        "p95_us": total("p95_us") / n,
        "speedup": speed,
        "relative_bytes": q / qref,
        "eta": speed * q / qref,
        "tbps": q / t / 1e6,
        "goal_us": cu * q / qref / n / 0.95,
        "pass95": sum(r["eta"] >= 0.95 for r in rows),
        "pass95_and_1_2": sum(r["eta"] >= 0.95 and r["speedup"] > 1.2 for r in rows),
        "special_count": sum(r["special"] for r in rows),
        "min_eta": min(r["eta"] for r in rows),
        "max_scratch": max(r["scratch"] for r in rows),
        "max_rel": max(r["maxrel"] for r in rows),
        "resident_bytes": total("resident") / n,
        "delta_bpw": 8
        * total("delta")
        / sum(r["variants"] * r["n"] * r["d"] for r in rows),
    }


def save(file, data, fields):
    groups = defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in fields)].append(r)
    with file.open("w") as handle:
        w = csv.DictWriter(
            handle, fieldnames=[*fields, *summarize(data)], lineterminator="\n"
        )
        w.writeheader()
        for key, rows in sorted(groups.items()):
            labels = dict(zip(fields, key))
            values = summarize(rows)
            w.writerow({**labels, **values})
            if file.name == "summary.csv" and labels["group"] == "span":
                print(
                    key,
                    *(
                        round(values[f], 4)
                        for f in (
                            "cu_us",
                            "fused_us",
                            "eta",
                            "speedup",
                            "pass95",
                            "cases",
                        )
                    ),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--manifest", type=Path, default=RESULTS / "direct12/manifest.json")
    layouts = p.add_mutually_exclusive_group()
    layouts.add_argument("--direct12", action="store_true")
    layouts.add_argument("--direct12-c", action="store_true")
    layouts.add_argument("--mapped-c", type=Path, help="audit_mapped.py output CSV")
    layouts.add_argument("--half", type=Path, help="audit_half.py output")
    layouts.add_argument("--flat", type=Path, help="audit_flat.py output")
    layouts.add_argument("--hot4", type=Path)
    p.add_argument("--if-smaller", action="store_true")
    p.add_argument("--kind", choices=tuple(KIND_CODES), default="b0")
    layouts.add_argument("--nib", type=Path, help="audit_nib.py output")
    p.add_argument(
        "--quad",
        choices=(20, 21, 22, 23, 24, 25, 26, 27, 38, 39, 40),
        type=int,
        default=20,
    )
    p.add_argument("--raw-first", action="store_true")
    p.add_argument("--zip-u8s", action="store_true")
    p.add_argument("--u8s-slots", nargs="+", type=int, choices=(1, 2, 3, 4), default=[])
    p.add_argument("--bounds", type=Path, default=RESULTS / "c90/bounds.csv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", default=["all"])
    p.add_argument("--rows", nargs="+", default=["1", "2", "4", "8", "1,8", "8,1"])
    p.add_argument("--groups", nargs="+", default=list(GROUPS))
    p.add_argument("--layers", nargs="+", type=int, default=[0, 18, 35])
    p.add_argument("--tags", nargs="+", type=int, default=[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[27119, 89333])
    p.add_argument("--samples", type=int, default=71)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--span-only", action="store_true")
    mode.add_argument("--isolated-only", action="store_true")
    args = p.parse_args()
    if args.mapped_c:
        args.direct12_c = True
    if args.direct12_c:
        if args.zip_u8s or args.u8s_slots:
            p.error("C streams do not use U8S")
        args.direct12 = True
    elif args.direct12:
        args.zip_u8s = True
        args.u8s_slots = [1, 2, 3, 4]
    data = [r for f in args.records for r in audit(f, args)]
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ["mode", "active_base", "variants", "group", "schedule"]
    for name, extra in [
        ("summary", []),
        ("requests", ["req"]),
        ("matrix", ["special"]),
        ("subsets", ["ids"]),
    ]:
        save(args.output / (name + ".csv"), data, [*fields, *extra])


if __name__ == "__main__":
    main()
