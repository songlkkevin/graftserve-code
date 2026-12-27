"""Check the paired BF16+C comparison and summarize isolated and span trials."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from budget import GROUPS, MODELS, SAMPLE
from directory import directory_bytes
from report import MODES, REQUESTS, aggregate

SHAPES = {
    "qkv": (6144, 4096),
    "o": (4096, 4096),
    "gate_up": (24576, 4096),
    "down": (4096, 12288),
}
STEPS = ("fast", "speed", "slim", "split", "limit")


def check(
    path, manifest, plan, ladder, audit=None, coverage=None, flat=None, shifted=None
):
    stress = path.name == "stress"
    models = ("s02",) if stress else ("s02", "s03", "s07") if ladder else MODELS
    layers = sorted({int(key.split(".")[1]) for key in manifest}) if stress else SAMPLE
    log = path.with_suffix(".log").read_text().splitlines()
    ordered = any(line.startswith("order ") and "'ordered'" in line for line in log)
    if set(plan) != set(GROUPS) or any(v not in range(5) for v in plan.values()):
        raise ValueError("Invalid frozen plan")
    admitted, permuted, complete = {}, {}, []
    actual_flat, actual_shift, failed_flat = {}, {}, set()
    extra = any(line.startswith("order ") and "'flat'" in line for line in log)
    if extra != (flat is not None):
        raise ValueError("Pass --flat exactly for the extra experiments")
    for line in log:
        if line.startswith(("directory ", "fallback ")):
            kind, layer, g, *data = line.split()
            key = int(layer), g
            if key in admitted:
                raise ValueError(("duplicate range", key))
            admitted[key] = kind == "directory"
            if kind == "directory" and int(data[0]) != directory_bytes(SHAPES[g]):
                raise ValueError(("prefix bytes", key))
            if coverage is not None:
                maximum, expected = coverage[key]
                if admitted[key] != expected or (expected and int(data[1]) != maximum):
                    raise ValueError(("CPU/GPU directory mismatch", key))
        elif line.startswith("shifted "):
            _, layer, g, size, prefix, maximum, digest = line.split()
            key = int(layer), g
            if (
                not extra
                or key in actual_shift
                or admitted.get(key) is not False
                or int(size) != shifted[key]
                or int(prefix) != directory_bytes(SHAPES[g], True)
                or not 0 < int(maximum) <= 4096
                or len(bytes.fromhex(digest)) != 32
            ):
                raise ValueError(("shifted root mismatch", key))
            actual_shift[key] = int(size)
        elif line.startswith("flat "):
            _, model, layer, g, code, size, digest = line.split()
            key = model, int(layer), g
            if (
                not extra
                or key in actual_flat
                or flat[key] != (int(code), int(size), digest)
                or not admitted[int(layer), g]
            ):
                raise ValueError(("single-table mismatch", key))
            actual_flat[key] = int(code), int(size), digest
        elif line.startswith("no_fit "):
            _, model, layer, g = line.split()
            key = model, int(layer), g
            if not extra or key in failed_flat or flat[key][1]:
                raise ValueError(("unexpected fallback", key))
            failed_flat.add(key)
        elif line.startswith("ordered "):
            _, name, layer, g, digest = line.split()
            key = name, int(layer), g
            if key in permuted or audit is None or digest != audit[key]:
                raise ValueError(("permuted C mismatch", key))
            permuted[key] = digest
        elif line.startswith("COMPLETE "):
            complete.append(line.split()[1])
    expected_permutations = {
        (m, i, g)
        for m, i, g in itertools.product(models, layers, GROUPS)
        if ordered and plan[g] in (3, 4) and (admitted[i, g] or (i, g) in actual_shift)
    }
    if list(models) != complete or set(admitted) != set(
        itertools.product(layers, GROUPS)
    ):
        raise ValueError("Incomplete model or Direct12 audit")
    if set(permuted) != expected_permutations:
        raise ValueError("Incomplete C order audit")
    if extra:
        if set(actual_shift) != {
            k for k, v in admitted.items() if not v and k[1] == "gate_up"
        }:
            raise ValueError("Missing shifted Direct12 result")
        if set(actual_flat) | failed_flat != {
            (m, i, g)
            for m, i, g in itertools.product(models, layers, GROUPS)
            if admitted[i, g]
        }:
            raise ValueError("Missing single-table result")
    steps = STEPS if ladder else ("limit",)
    variants = (
        ["cublas"]
        + [r + "/" + s for s in steps for r in ("bf16", "direct12")]
        + ["buffered"]
    )
    if ordered:
        variants.append("ordered")
    if extra:
        variants = (
            ["cublas", "bf16/limit", "ordered"]
            + (["adaptive"] if stress else [])
            + ["flat"]
        )
    requests = ("1", "8") if ladder else tuple(REQUESTS)
    seeds = (40217,) if ladder else (27119, 89333)
    rows = {}
    for model in models:
        for line in (path / (model + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            g, layer, method = r["group"], r["layer"], r["variant"]
            k = model, layer, g, r["req"], r["seed"], r["mode"], method
            groups = GROUPS if g == "span" else [g]
            b, d, h = zip(*(manifest[f"{model}.{layer}.{v}"] for v in groups))
            count = sum(SHAPES[v][0] * SHAPES[v][1] for v in groups)
            io = 2 * REQUESTS[r["req"]] * sum(sum(SHAPES[v]) for v in groups)
            base = prefix = delta = 0
            schedule, physical = [], []
            actual_codes = str(r["code"]).split(",")
            for idx, (v, bb, dd, hh) in enumerate(zip(groups, b, d, h)):
                key = model, layer, v
                choice = 0
                if method == "buffered" and admitted[layer, v]:
                    choice = 1 if ordered else plan[v]
                elif method in ("ordered", "adaptive", "flat"):
                    if admitted[layer, v]:
                        choice = plan[v]
                    elif method in ("adaptive", "flat") and (layer, v) in actual_shift:
                        choice = 5
                        bb = actual_shift[layer, v]
                    if choice in (3, 4, 5):
                        hh = permuted[key]
                    if method == "flat" and key in actual_flat:
                        choice = 6
                        code, dd, hh = actual_flat[key]
                        if int(actual_codes[idx]) != code:
                            raise ValueError(("wrong flat tag", key))
                base += bb
                delta += dd
                if choice:
                    prefix += directory_bytes(SHAPES[v], choice == 5)
                schedule.append(choice)
                physical.append(hh)
            if method.startswith("bf16/"):
                base = 2 * count
            ref = 4 * count + io
            q = ref if method == "cublas" else base + delta + prefix + io
            chosen = ",".join(map(str, schedule)) if g == "span" else schedule[0]
            storage = (
                "dense"
                if method == "cublas"
                else "bf16"
                if method.startswith("bf16/")
                else "direct12"
            )
            if (
                k in rows
                or r["model"] != model
                or r["size"] != 8
                or r["storage"] != storage
                or r["n"] * r["d"] != count
                or (r["base"], r["delta"], r["index_bytes"]) != (base, delta, prefix)
                or (r["q"], r["qref"]) != (q, ref)
                or r["schedule"] != (None if method == "cublas" else chosen)
                or r["stream_sha256"] != ",".join(h)
                or r["delta_sha256"] != ",".join(physical)
                or not 0 <= r["maxrel"] <= 0.004
                or len(r["ns"]) != 71
                or min(r["ns"]) <= 0
                or abs(statistics.median(r["ns"]) / 1000 - r["p50_us"]) > 0.00051
            ):
                raise ValueError(("invalid record", k))
            rows[k] = r
    grid = itertools.product(
        models, layers, [*GROUPS, "span"], requests, seeds, MODES, variants
    )
    if set(rows) != {k for k in grid if k[2] == "span" or k[4] != 89333}:
        raise ValueError(("incomplete grid", path, len(rows)))
    for k, r in rows.items():
        ref = rows[(*k[:-1], "cublas")]
        if r["ref_us"] != ref["p50_us"] or any(
            r[field] != ref[field]
            for field in ("xseed", "root_sha256", "target_sha256")
        ):
            raise ValueError(("unpaired", k))
    print(path.name, len(rows), "validated", max(r["maxrel"] for r in rows.values()))
    return list(rows.values()), variants


def save(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(data, names, goal=0.90):
    output = []
    for mode, g, name in itertools.product(MODES, ["span", *GROUPS], names):
        rows = [
            r for r in data if (r["mode"], r["group"], r["variant"]) == (mode, g, name)
        ]
        for label in ["all", *sorted({r["model"] for r in rows})]:
            subset = [r for r in rows if label in ("all", r["model"])]
            summary = aggregate(subset, goal)
            record = dict(model=label, mode=mode, projection=g, variant=name, **summary)
            record.update(
                relative_bytes=sum(r["q"] for r in subset)
                / sum(r["qref"] for r in subset),
                tbps=sum(r["q"] for r in subset)
                / sum(r["p50_us"] for r in subset)
                / 1e6,
                over_1_2=sum(r["ref_us"] > 1.2 * r["p50_us"] for r in subset),
                max_relative_error=max(r["maxrel"] for r in subset),
            )
            if g == "span" and label == "all":
                print(
                    mode,
                    name,
                    *(
                        round(summary[f], 5)
                        for f in ("us", "speedup", "eta", "budget_us")
                    ),
                    summary["passed"],
                    record["over_1_2"],
                )
            output.append(record)
    return output


def layer_summary(data, names, goal=0.90):
    rows = []
    for mode, layer, variant in itertools.product(
        MODES, sorted({r["layer"] for r in data}), names
    ):
        subset = [
            r
            for r in data
            if (r["mode"], r["layer"], r["variant"], r["group"])
            == (mode, layer, variant, "span")
        ]
        rows.append(
            {
                "mode": mode,
                "layer": layer,
                "variant": variant,
                **aggregate(subset, goal),
                "over_1_2": sum(r["ref_us"] > 1.2 * r["p50_us"] for r in subset),
            }
        )
    return rows


def validate_run(root, plan, stages):
    with (root / "before.log").open() as src:
        devices = {r[1]: r for r in csv.reader(src, skipinitialspace=True)}
    with (root / "after.log").open() as src:
        after = {r[1]: r for r in csv.reader(src, skipinitialspace=True)}
    identifiers = set()
    for stage in stages:
        lines = (root / (stage + ".log")).read_text().splitlines()
        (gpu,) = [line.split()[0] for line in lines if line.startswith("GPU-")]
        identifiers.add(gpu)
        if gpu not in devices or gpu not in after or "H20" not in devices[gpu][2]:
            raise ValueError(("Missing H20", stage))
        if int(devices[gpu][3]) >= 300 or int(devices[gpu][4]) >= 5:
            raise ValueError(("Device busy before measurement", stage))
    if len(identifiers) != 1:
        raise ValueError("Expected a single GPU throughout the paired run")
    (expected,) = [
        r.split()[0]
        for r in (root / "sha256").read_text().splitlines()
        if r.endswith("/plan.json")
    ]
    if hashlib.sha256(plan.read_bytes()).hexdigest() != expected:
        raise ValueError("Plan changed after tuning")


def profile(root):
    launches = [
        line.split()[1:]
        for line in (root / "profile.log").read_text().splitlines()
        if line.startswith("PROFILE ")
    ]
    names = ["bf16/limit", "direct12/limit", "buffered"]
    if any(a[3] == "ordered" for a in launches):
        names.append("ordered")
    expected = itertools.product(("1", "8"), GROUPS, names)
    if [(a[1], a[2], a[3]) for a in launches] != list(expected):
        raise ValueError("profiling order")
    values = defaultdict(dict)
    kernels = {}
    for row in csv.reader((root / "ncu.csv").open()):
        if len(row) < 15 or not row[0].isdigit() or "product<" not in row[4]:
            continue
        i = int(row[0])
        kernels[i] = row[4]
        values[i][row[-3]] = float(row[-1].replace(",", ""))
    if len(values) != len(launches):
        raise ValueError(("incomplete profile", len(values)))
    rows = []
    for i, (model, height, group, name, code, schedule) in zip(
        sorted(values), launches
    ):
        stats = values[i]

        def find(substring, stats=stats):
            (result,) = [v for k, v in stats.items() if substring in k]
            return result

        if ("Buffered" in kernels[i]) != (
            name in ("ordered", "buffered") and int(schedule) > 0
        ):
            raise ValueError(("mismatched profile", i))
        n, d = SHAPES[group]
        packets = n * d // 512
        us = find("duration") / 1000
        rows.append(
            {
                "model": model,
                "layer": 18,
                "height": height,
                "projection": group,
                "variant": name,
                "code": code,
                "schedule": schedule,
                "us": us,
                "read_bytes": int(find("dram__bytes_read")),
                "write_bytes": int(find("dram__bytes_write")),
                "measured_tbps": (find("dram__bytes_read") + find("dram__bytes_write"))
                / us
                / 1e6,
                "active_warps_pct": find("warps_active"),
                "issue_active_pct": find("issue_active.avg"),
                "instructions_per_packet": find("inst_executed.sum") / packets,
                "lds_bank_conflicts_per_packet": find("bank_conflicts") / packets,
                "long_scoreboard": find("long_scoreboard"),
                "short_scoreboard": find("short_scoreboard"),
                "mio_throttle": find("mio_throttle"),
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--audit", type=Path, help="Full independent C order_audit.csv")
    p.add_argument("--coverage", type=Path, help="Full Direct12 coverage.csv")
    p.add_argument("--stress", type=Path, help="Additional layers manifest for S02")
    p.add_argument(
        "--flat", type=Path, help="Single-table CPU audit with 1,296 SHA-256/size rows"
    )
    p.add_argument("--goal", type=float, default=0.90)
    a = p.parse_args()
    if not 0 < a.goal <= 1:
        p.error("Invalid target")
    plan = json.loads(a.plan.read_text())
    manifest = json.loads(a.manifest.read_text())
    a.out.mkdir(exist_ok=True)
    audit = coverage = flat = None
    shifted = {}
    if a.audit:
        with a.audit.open() as src:
            audit = {
                (r["model"], int(r["layer"]), r["group"]): r["ordered_sha256"]
                for r in csv.DictReader(src)
            }
        if len(audit) != 1296:
            p.error("Incomplete C audit")
    if a.coverage:
        from directory import LARGE

        guarded = "D12_GUARDED" in (a.plan.parent / "flags.txt").read_text()
        coverage = {}
        with a.coverage.open() as src:
            for r in csv.DictReader(src):
                if r["start"] == "108":
                    shifted[int(r["layer"]), r["group"]] = int(r["size"])
                if r["start"] != "110":
                    continue
                group = r["group"]
                cap = int(r["cap"])
                if guarded:
                    cap = LARGE.get(SHAPES[group], cap)
                maximum = int(r["largest"])
                coverage[int(r["layer"]), group] = maximum, maximum <= cap
        if len(coverage) != 144:
            p.error("Incomplete capacity audit")
    if a.flat:
        if not (a.audit and a.coverage and len(shifted) == 144):
            p.error("Supply completed coverage and C audits")
        flat = {}
        with a.flat.open() as src:
            for r in csv.DictReader(src):
                key = r["model"], int(r["layer"]), r["group"]
                code = (
                    (10 if r["width"] == "9" else 0)
                    + int(r["cap"]) // 32
                    + (4 if r["raw_limit"] == "64" else 0)
                )
                flat[key] = code, int(r["size"]), r["sha256"]
        if set(flat) != set(audit):
            p.error("Incomplete single-table audit")
    stages = ["paired"]
    if (a.run / "ladder").is_dir():
        stages.append("ladder")
    if a.stress:
        stages.append("stress")
    validate_run(a.run, a.plan, stages)
    for stage in stages:
        ref = json.loads(a.stress.read_text()) if stage == "stress" else manifest
        data, names = check(
            a.run / stage, ref, plan, stage == "ladder", audit, coverage, flat, shifted
        )
        save(a.out / (stage + ".csv"), summarize(data, names, a.goal))
        if stage == "stress":
            save(a.out / "stress_layers.csv", layer_summary(data, names, a.goal))
    if (a.run / "ncu.csv").exists():
        save(a.out / "profile.csv", profile(a.run))


if __name__ == "__main__":
    main()
