"""Check the CPU survey archives and aggregate per-layer and per-model sizes."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from layout import GROUPS, LAYERS, shape, specialization, test_layers

HASHES = ("root_sha256", "target_sha256", "delta_sha256")
NAMES = tuple(f"s{i:02}" for i in range(1, 11))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def write(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dims(size, group):
    return sum(shape(size, p)[0] for p in GROUPS[group]), shape(size, GROUPS[group][0])[
        1
    ]


def obj(path):
    return json.loads(path.read_text())


def capacity(size, name, rows):
    def total(k):
        return sum(x[k] for x in rows)

    layers = defaultdict(lambda: [0, 0])
    for x in rows:
        layers[x["layer"]][0] += x["delta_bytes"] * 8
        layers[x["layer"]][1] += x["elements"]
    bpw = [a / b for a, b in layers.values()]
    count = total("elements")
    sample = [x for x in rows if x["layer"] in test_layers(size)]
    return {
        "size": size,
        "model": name,
        "matrices": len(rows),
        "elements": count,
        "delta_bytes": total("delta_bytes"),
        "bpw": 8 * total("delta_bytes") / count,
        "delta_compression": count * 2 / total("delta_bytes"),
        "sample_bpw": 8
        * sum(x["delta_bytes"] for x in sample)
        / sum(x["elements"] for x in sample),
        "layers_pass": sum(b < 6.5 for b in bpw),
        "layers": len(layers),
        "min_layer": min(bpw),
        "max_layer": max(bpw),
        "worst_layer": max(layers, key=lambda i: layers[i][0] / layers[i][1]),
        "frac_changed": total("changed") / count,
        "low_changed": min(x["changed"] / x["elements"] for x in rows),
        "max_ulp_p99": max(x["ulp_p99"] for x in rows),
        "max_ulp_p999": max(x["ulp_p999"] for x in rows),
        "frac_short": 2 * total("shorts") / count,
        "frac_literal": 2 * total("literals") / count,
        "frac_heavy": total("heavy") / total("blocks"),
        "width9": sum(x["width"] == 9 for x in rows),
        "generic": sum(x["tag"] < 64 for x in rows),
    }


@lru_cache(maxsize=16)
def nan_digest(elements):
    """Fingerprint a repeated BF16 0x7fc0 in bounded memory."""
    h = hashlib.sha256()
    block = b"\xc0\x7f" * (1 << 20)
    for offset in range(0, elements * 2, len(block)):
        h.update(block[: elements * 2 - offset])
    return h.hexdigest()


def audit_cpu(size, cpu, out, partial, reserve=False):
    models = obj(out / "models.json")
    slices = obj(out / "slices.json")
    check([m["id"] for m in models] == list(NAMES), models[0])
    check(len({m["repo"].split("/")[0].lower() for m in models}) == 10, size)
    names = NAMES
    if reserve and size == 32:
        alt = next(x for x in obj(out / "alternates.json") if x["id"] == "alt03")
        check(
            alt["outside_frame"]
            and alt["repo"].split("/")[0]
            not in {m["repo"].split("/")[0] for m in models},
            alt["repo"],
        )
        models.append(dict(alt, id="s11"))
        slices["s11"] = alt
        names = (*names, "s11")
    index = {}
    roots = {}
    rows = []
    caps = []
    hashes = {}
    for name in ("base", *names):
        if name != "base" and partial and not (cpu / (name + ".csv")).exists():
            continue
        meta = obj(cpu / (name + ".json"))
        hashes[name] = meta
        check(all(meta[k] == slices[name][k] for k in ("repo", "revision")), name)
        if name == "base":
            continue
        model = next(m for m in models if m["id"] == name)
        check(
            all(
                meta[k] == model[k]
                for k in ("repo", "revision", "shards")
                if k in model
            ),
            name,
        )
        batch = []
        with (cpu / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                x = {
                    k: v if k in (*HASHES, "model", "group") else int(v)
                    for k, v in r.items()
                }
                i, g = x["layer"], x["group"]
                n = math.prod(dims(size, g))
                key = (name, i, g)
                check(
                    x["size"] == size and x["model"] == name and key not in index, key
                )
                check(
                    x["elements"] == x["blocks"] * 512 == n and x["width"] in (8, 9),
                    key,
                )
                check(
                    x["delta_bytes"] % 128 == 0 and 4 < 8 * x["delta_bytes"] / n < 21,
                    key,
                )
                check(
                    0 <= x["changed"] <= n and x["shorts"] + x["literals"] <= n // 2,
                    key,
                )
                check(
                    x["tag"]
                    == specialization(
                        [
                            x[k]
                            for k in (
                                "width",
                                "shorts",
                                "literals",
                                "heavy",
                                "peak",
                                "more",
                                "blocks",
                                "max_short",
                            )
                        ]
                    ),
                    key,
                )
                for k in HASHES:
                    check(len(bytes.fromhex(x[k])) == 32, (key, k))
                check(roots.setdefault((i, g), x[HASHES[0]]) == x[HASHES[0]], key)
                index[key] = x
                batch.append(x)
        check(
            {(x["layer"], x["group"]) for x in batch}
            == set(itertools.product(range(LAYERS[size]), GROUPS)),
            name,
        )
        cap = capacity(size, name, batch)
        check(cap["elements"] == {14: 13212057600, 32: 31205621760}[size], cap)
        matched = sum(x["target_sha256"] == nan_digest(x["elements"]) for x in batch)
        check(
            matched == (256 if size == 32 and name == "s08" else 0),
            (size, name, matched),
        )
        cap["all_nan_matrices"] = matched
        cap["status"] = (
            "invalid_all_nan"
            if matched
            else "reserve_alt03"
            if name == "s11"
            else "original"
        )
        cap["repo"] = model["repo"]
        rows.extend(batch)
        caps.append(cap)
        print(
            size,
            name,
            "bpw",
            round(cap["bpw"], 4),
            "pass",
            cap["layers_pass"],
            "changed",
            round(100 * cap["frac_changed"], 3),
        )
    write(out / "matrices.csv", rows)
    write(out / "capacity.csv", caps)
    (out / "shards.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return index, caps


def aggregate(size, index, caps, out):
    layers = []
    for m in caps:
        for layer in range(LAYERS[size]):
            row = [index[m["model"], layer, g] for g in GROUPS]
            count = sum(x["elements"] for x in row)
            delta = sum(x["delta_bytes"] for x in row)
            layers.append(
                {
                    "size": size,
                    "model": m["model"],
                    "layer": layer,
                    "elements": count,
                    "delta_bytes": delta,
                    "bpw": 8 * delta / count,
                    **{
                        x["group"] + "_bpw": 8 * x["delta_bytes"] / x["elements"]
                        for x in row
                    },
                }
            )
    if out is not None:
        write(out / "layers.csv", layers)
    elements = sum(x["elements"] for x in caps)
    delta = sum(x["delta_bytes"] for x in caps)
    return {
        "size": size,
        "models": len(caps),
        "models_below_6_5": sum(x["bpw"] < 6.5 for x in caps),
        "layers": len(layers),
        "layers_below_6_5": sum(x["bpw"] < 6.5 for x in layers),
        "matrices": sum(x["matrices"] for x in caps),
        "elements": elements,
        "delta_bytes": delta,
        "bpw": 8 * delta / elements,
        "compression": 2 * elements / delta,
        "median_model_bpw": np.median([x["bpw"] for x in caps]),
        "p95_layer_bpw": np.percentile([x["bpw"] for x in layers], 95),
        "max_layer_bpw": max(x["bpw"] for x in layers),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path, help="archive root containing cpu/, or QS_WORK with --cpu-only")
    p.add_argument("--out", type=Path, default=Path("results/qscale"))
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--cpu-only",
        action="store_true",
        help="use QS_WORK as raw and only report capacity",
    )
    p.add_argument(
        "--reserve",
        action="store_true",
        help="include separate S11 / alt03 statistics for 32B",
    )
    args = p.parse_args()
    totals = []
    for size in (14, 32):
        out = args.out / str(size)
        cpu = (args.raw if args.cpu_only else args.raw / "cpu") / str(size)
        if args.partial and not (cpu / "base.json").exists():
            continue
        index, caps = audit_cpu(size, cpu, out, args.partial, args.reserve)
        if caps:
            aggregate(size, index, caps, out)
            original = [x for x in caps if x["model"] in NAMES]
            valid = [x for x in original if not x["all_nan_matrices"]]
            cohorts = {"original": original}
            if len(valid) < len(original):
                cohorts["original_excluding_all_nan"] = valid
            extra = [x for x in caps if x["status"] == "reserve_alt03"]
            if extra:
                cohorts["excluding_all_nan_plus_alt03"] = valid + extra
            for label, batch in cohorts.items():
                if batch:
                    totals.append(
                        {"cohort": label, **aggregate(size, index, batch, None)}
                    )
                    print(size, label, totals[-1]["bpw"])
    write(args.out / "totals.csv", totals)


if __name__ == "__main__":
    main()
