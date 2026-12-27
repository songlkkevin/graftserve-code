"""Create the Direct12 + frozen C audit manifest and historical timing budgets."""

import csv
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[4] / "results"
C90 = RESULTS / "q8_gpu/c90"
SAMPLE = (0, 18, 35)
MODELS = [f"s{i:02}" for i in range(2, 11)]
GROUPS = ["qkv", "o", "gate_up", "down"]
# sum over both models' activation rows for each request
ROWS = [2, 4, 8, 16, 9, 9]
IO = 2 * (6144 + 4096 + 4096 + 4096 + 24576 + 4096 + 4096 + 12288)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(folder):
    roots = {
        (int(r["layer"]), r["group"]): r
        for r in read(RESULTS / "decode/pair_delta/bases.csv")
        if r["reference"] == "qwen3"
    }
    bounds = read(C90 / "bounds.csv")
    if len(roots) != 144 or len(bounds) != 1296:
        raise ValueError("incomplete byte audit")
    manifest = {}
    counts = {}
    for r in bounds:
        i, g, m = int(r["layer"]), r["group"], r["model"]
        b = roots[i, g]
        key = f"{m}.{i}.{g}"
        if (
            r["elements"] != b["elements"]
            or key in counts
            or m not in MODELS
            or r["codec"] != "c"
        ):
            raise ValueError(("inconsistent audit", key))
        counts[key] = (int(r["elements"]), int(b["direct12"]), int(r["bytes"]))
        if i in SAMPLE:
            manifest[key] = [*counts[key][1:], r["sha256"]]
    if len(manifest) != 108:
        raise ValueError("incomplete sample")
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    for models in [[m] for m in MODELS] + [MODELS]:
        for scope, layers in (("all", range(36)), ("sample", SAMPLE)):
            keys = [f"{m}.{i}.{g}" for m in models for i in layers for g in GROUPS]
            n, b, c = map(sum, zip(*(counts[k] for k in keys)))
            io = IO * sum(ROWS) * len(layers) * len(models)
            fraction = ((b + c) * len(ROWS) + io) / (4 * n * len(ROWS) + io)
            row = {
                "model": models[0] if len(models) == 1 else "all",
                "scope": scope,
                "base_bpw": 8 * b / n,
                "delta_bpw": 8 * c / n,
                "q_ratio": fraction,
                "speed_at_90": 0.9 / fraction,
            }
            for mode in ("direct", "graph"):
                key = f"{mode}_budget_us"
                row[key] = ""
                if scope == "sample":
                    (ref,) = [
                        r
                        for r in read(C90 / "crossed.csv")
                        if r["model"] == "+".join(models)
                        and r["mode"] == mode
                        and r["group"] == "span"
                        and r["policy"] == "c_limit"
                    ]
                    if abs(float(ref["delta_bpw_sample"]) - 8 * c / n) > 1e-6:
                        raise ValueError("delta byte mismatch")
                    row[key] = float(ref["cu_us"]) * fraction / 0.9
            rows.append(
                {k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()}
            )
    with (folder / "budget.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Historical budgets only", rows[-2:])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
