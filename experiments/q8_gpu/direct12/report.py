"""Validate complete, paired Qwen3-8B spans and pool P50 times and bytes."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

from budget import GROUPS, IO, MODELS, SAMPLE
from directory import directory_bytes

REQUESTS = {"1": 2, "2": 4, "4": 8, "8": 16, "1,8": 9, "8,1": 9}
MODES = ("direct", "graph")
VARIANTS = ("cublas", "original", "chosen")


def read_card(path, plan, manifest):
    flags = (path.parent / "flags.txt").read_text()
    buffered = "D12_BUFFERED" in flags
    amounts = {}
    ordered = {}
    if buffered:
        shapes = {
            "qkv": (6144, 4096),
            "o": (4096, 4096),
            "gate_up": (24576, 4096),
            "down": (4096, 12288),
        }
        for line in (path / "test.log").read_text().splitlines():
            if line.startswith("ordered "):
                _, name, layer, group, sha = line.split()
                key = name, int(layer), group
                if key in ordered or len(bytes.fromhex(sha)) != 32:
                    raise ValueError(("duplicate or malformed C digest", key))
                ordered[key] = sha
                continue
            if not line.startswith(("directory ", "fallback ")):
                continue
            kind, layer, group, *other = line.split()
            key = (int(layer), group)
            length = 0 if kind == "fallback" else directory_bytes(shapes[group])
            if key in amounts or (length and int(other[0]) != length):
                raise ValueError(("incorrect literal directory", key))
            amounts[key] = length
        if set(amounts) != set(itertools.product(SAMPLE, GROUPS)):
            raise ValueError("incomplete Direct12 index audit")
        wanted = {
            (model, layer, group)
            for model, layer, group in itertools.product(MODELS, SAMPLE, GROUPS)
            if "D12_ORDERED" in flags
            and plan[group] in (3, 4)
            and amounts[layer, group]
        }
        if set(ordered) != wanted:
            raise ValueError("incomplete or unexpected C permutation audit")
    card, uuid = (path / "device").read_text().split()
    for stage in ("before", "ready", "after"):
        with (path / (stage + ".log")).open() as f:
            name, dev, mem, util = {
                r[0]: r[1:] for r in csv.reader(f, skipinitialspace=True)
            }[card]
        if (
            name != uuid
            or "H20" not in dev
            or (stage != "after" and (int(mem) >= 300 or int(util) >= 5))
        ):
            raise ValueError(("GPU mismatch or busy", path, stage))
    if (path / "plan.sha256").read_text().split()[0] != hashlib.sha256(
        (path.parent / "plan.json").read_bytes()
    ).hexdigest():
        raise ValueError("changed tuning plan")
    seen = {}
    for model in MODELS:
        with (path / (model + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                if r["group"] != "span":
                    continue
                layer, req, variant = r["layer"], r["req"], r["variant"]
                key = (model, layer, req, r["seed"], r["mode"], variant)
                if (
                    key in seen
                    or r["storage"] != "direct12"
                    or r["model"] != model
                    or r["size"] != 8
                ):
                    raise ValueError(("duplicate or wrong case", key))
                b, c, h = zip(*(manifest[f"{model}.{layer}.{g}"] for g in GROUPS))
                io = IO * REQUESTS[req]
                qref = 4 * 192937984 + io
                extra = 0
                if variant == "chosen" and buffered:
                    extra = sum(amounts[layer, g] for g in GROUPS if plan[g])
                if r.get("index_bytes", 0) != extra:
                    raise ValueError(("wrong literal index bytes", key))
                physical = [
                    ordered.get((model, layer, g), digest)
                    if variant == "chosen"
                    else digest
                    for g, digest in zip(GROUPS, h)
                ]
                if r["delta_sha256"] != ",".join(physical):
                    raise ValueError(("wrong physical C digest", key))
                q = qref if variant == "cublas" else sum(b) + sum(c) + io + extra
                schedule = (
                    None
                    if variant == "cublas"
                    else ",".join(
                        str(plan[g] if variant == "chosen" else 0) for g in GROUPS
                    )
                )
                if (
                    r["schedule"],
                    r["base"],
                    r["delta"],
                    r["stream_sha256"],
                    r["q"],
                    r["qref"],
                ) != (schedule, sum(b), sum(c), ",".join(h), q, qref):
                    raise ValueError(("wrong bytes or plan", key))
                if (
                    len(r["ns"]) != 71
                    or min(r["ns"]) <= 0
                    or abs(statistics.median(r["ns"]) / 1000 - r["p50_us"]) > 0.00051
                    or not 0 <= r["maxrel"] <= 0.004
                ):
                    raise ValueError(("bad samples", key))
                seen[key] = r
    grid = itertools.product(MODELS, SAMPLE, REQUESTS, (27119, 89333), MODES, VARIANTS)
    if set(seen) != set(grid):
        raise ValueError(("incomplete grid", path, len(seen)))
    for key, r in seen.items():
        ref = seen[(*key[:-1], "cublas")]
        if r["ref_us"] != ref["p50_us"] or any(
            r[k] != ref[k] for k in ("xseed", "root_sha256", "target_sha256")
        ):
            raise ValueError(("unpaired", key))
    return uuid, list(seen.values())


def aggregate(rows, goal=0.90):
    def total(k):
        return sum(r[k] for r in rows)

    speed = total("ref_us") / total("p50_us")
    ratio = total("q") / total("qref")
    return {
        "cases": len(rows),
        "cu_us": total("ref_us") / len(rows),
        "us": total("p50_us") / len(rows),
        "speedup": speed,
        "eta": speed * ratio,
        "budget_us": total("ref_us") * ratio / (goal * len(rows)),
        "passed": sum(
            r["ref_us"] / r["p50_us"] > 1.2
            and r["ref_us"] * r["q"] >= goal * r["qref"] * r["p50_us"]
            for r in rows
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    plan = json.loads((args.run / "plan.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    rows = []
    uuids = set()
    for path in sorted(args.run.glob("card[0-9]*")):
        uuid, batch = read_card(path, plan, manifest)
        if uuid in uuids:
            raise ValueError("duplicate GPU")
        uuids.add(uuid)
        rows.extend(batch)
    if not rows:
        p.error("No validation measurements")
    print(f"{len(uuids)} H20, frozen plan {plan}")
    summary = []
    for model, mode, variant in itertools.product(
        [*MODELS, "all"], MODES, VARIANTS[1:]
    ):
        subset = [
            r
            for r in rows
            if r["mode"] == mode
            and r["variant"] == variant
            and model in (r["model"], "all")
        ]
        out = {
            "model": model,
            "mode": mode,
            "variant": variant,
            "gpus": len(uuids),
            **aggregate(subset),
        }
        summary.append(out)
        if model == "all":
            print(out)
    with (args.run / "summary.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
