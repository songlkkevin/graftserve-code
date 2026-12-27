"""Compare one root and one online delta to cuBLAS x2 and the main U8S kernel."""

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels"))
from baselines.reference import dense_reference
from benchmarks.bench import capture, check_output, time_graphs
from benchmarks.layers import GROUPS, LAYERS, MODELS, matrix
from benchmarks.metrics import replay_order, summary
from decode.dispatch import Engine, Streams, bf16
from device import Plugin
from schemes import POLICIES, PROJECTIONS, ROOTS, resolve


def exact(outputs, references, label):
    for i, (y, z) in enumerate(zip(outputs, references)):
        a, b = y.view(torch.int16), z.view(torch.int16)
        if not torch.equal(a, b):
            raise ValueError((label, i, (a != b).sum().item()))


def prepare(args, eng, plugin, model, layer, group):
    root, target = [
        matrix(args.cache / m, args.index[m], layer, group) for m in (args.reference, model)
    ]
    weights = [bf16(t) for t in (root, target)]
    primary = eng.packer.pack("r12", root, None)

    mode, formats = resolve(args.base, args.policy, group)
    shared = plugin.base(eng.packer, root, mode)
    bank = plugin.upload(shared, target, formats)
    exact(bank.restore(), weights, "pair restore")
    # Duplicate inactive slots to keep the production U8S bank's stride.
    # Only the requested slot and slot 0 are ever used in the timed region.
    tags = eng._upload("u8s", root, target)
    ref = Streams(eng, root.shape, torch.from_numpy(primary).cuda(), [tags] * 4).joint()
    slot = list(MODELS[args.family]).index(model) or 1
    whole = ref.restore()
    exact([whole[0], whole[slot]], weights, "U8S restore")
    print(
        model,
        layer,
        group,
        bank.format,
        bank.aliases,
        round(8 * bank.target.numel() / root.size, 4),
    )
    return weights, ref, bank, slot


def entries(eng, prepared, model, layer, group, req, seed):
    weights, ref, bank, slot = prepared
    n, d = bank.shape
    rows = [int(i) for i in req.split(",")]
    if len(rows) == 1:
        rows *= 2
    xseed = seed + 100003 * list(GROUPS).index(group) + 101 * layer
    gen = torch.Generator(device="cuda").manual_seed(xseed)
    x = [torch.randn(m, d, dtype=torch.bfloat16, device="cuda", generator=gen) for m in rows]
    fp32 = [a.float() @ w.float().T for a, w in zip(x, weights)]
    io = 2 * sum(rows) * (n + d)
    joint = ref.prepare_decode(x, ids=[0, slot])
    commands = [
        ("cublas", eng.dense(weights, x, cublas=True), 4 * n * d),
        ("u8s", joint, joint.weight_bytes),
        ("pair", bank.prepare_decode(x), bank.size),
    ]
    group_entries = []
    for key, cmd, size in commands:
        graph = capture(cmd)
        for t in cmd.out:
            t.fill_(float("nan"))
        graph.replay()
        rel, peak = check_output(cmd.out, fp32)
        if key != "cublas":
            oracle = dense_reference(eng, weights, x, cmd.parts)()
            exact(cmd.out, oracle, key + " reduction")
        r = {
            "model": model,
            "xseed": xseed,
            "storage": bank.mode,
            "layer": layer,
            "group": group,
            "req": req,
            "seed": seed,
            "n": n,
            "d": d,
            "fmt": bank.format,
            "delta_sha256": bank.delta_sha256,
            "aliases": bank.aliases,
            "method": key,
            "base": bank.base.numel(),
            "delta": bank.target.numel(),
            "original": joint.weight_bytes - ref.sizes[0],
            "original_base": ref.sizes[0],
            "q": size + io,
            "qref": 4 * n * d + io,
            "parts": cmd.parts,
            "scratch": cmd.scratch,
            "maxrel": rel,
            "maxabs": peak,
            "us": [],
        }
        group_entries.append({"fn": cmd, "graph": graph, "record": r})
    # Check a second input in the same buffers before timing. A graph that
    # accidentally retains packed activations from capture will fail.
    saved = [t.clone() for t in x]
    for t in x:
        t.zero_()
    for entry in group_entries:
        entry["graph"].replay()
        if any(torch.count_nonzero(y).item() for y in entry["fn"].out):
            raise ValueError("Graph did not consume the updated activations")
    for t, original in zip(x, saved):
        t.copy_(original)
    for entry in group_entries:
        entry["graph"].replay()
    return group_entries


def measure(args, groups, seed, out):
    batch = [e for group in groups for e in group]
    if args.ncu:
        order = replay_order(len(groups), 3, random.Random(seed))
        for i in order:
            batch[i]["fn"]()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for i in order:
            e = batch[i]
            r = e["record"]
            args.label += 1
            r["counter"] = f"pd{args.label:06d}"
            with torch.cuda.nvtx.range(r["counter"]):
                e["fn"]()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        for e in batch:
            out.write(json.dumps(e["record"], allow_nan=False, separators=(",", ":")) + "\n")
        return
    if args.direct:
        for e in batch:
            e["graph"] = Direct(e["fn"])
    time_graphs(batch, args.warmup, args.samples, seed, len(groups))
    for group in groups:
        ref = group[0]["record"]["us"]
        times = []
        for e in group:
            r = e["record"]
            r.update(summary(ref, r["us"], r["qref"], r["q"]))
            times.append(r["p50_us"])
            r["ns"] = [round(t * 1000) for t in r.pop("us")]
            out.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
        print(
            r["req"],
            seed,
            r["layer"],
            r["group"],
            *[round(t, 2) for t in times],
            round(r["speedup"], 3),
            round(r["eta"], 3),
        )
    out.flush()


class Direct:
    def __init__(self, fn):
        self.replay = fn


class Chain:
    def __init__(self, commands):
        self.calls = commands
        self.out = [y for c in commands for y in c.out]

    def __call__(self):
        for c in self.calls:
            c()
        return self.out


def chain(segments):
    result = []
    for entries_one_method in zip(*segments):
        commands = [e["fn"] for e in entries_one_method]
        records = [e["record"] for e in entries_one_method]
        r = dict(records[0])
        r["group"] = "span"
        r["n"] = sum(x["n"] * x["d"] for x in records)
        r["d"] = 1
        for k in ("base", "delta", "original", "original_base", "q", "qref", "scratch"):
            r[k] = sum(x[k] for x in records)
        for k in ("maxrel", "maxabs"):
            r[k] = max(x[k] for x in records)
        for k in ("fmt", "aliases", "parts", "storage", "xseed", "delta_sha256"):
            r[k] = ",".join(str(x[k]) for x in records)
        r["us"] = []
        calls = Chain(commands)
        ref = [a.clone() for a in calls.out]
        graph = capture(calls)
        for y in calls.out:
            y.fill_(float("nan"))
        graph.replay()
        for x, y in zip(calls.out, ref):
            if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                raise RuntimeError("Span output mismatch")
        result.append({"fn": calls, "graph": graph, "record": r})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=MODELS, default="qwen3")
    p.add_argument("--reference")
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--manifest", type=Path, default=Path("slices.json"))
    p.add_argument("--cache", type=Path, default=Path("weights"))
    p.add_argument("--targets", nargs="+", default=["guard"])
    p.add_argument("--layers", type=int, nargs="+", default=None)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=["qkv", "o", "gate_up", "down"])
    p.add_argument("--rows", nargs="+", default=["1", "2", "4", "8", "1,8", "8,1"])
    p.add_argument("--seeds", nargs="+", type=int, default=[2701, 2702, 2703])
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--samples", type=int, default=83)
    p.add_argument("--policy", choices=POLICIES, default="fixed")
    p.add_argument("--base", choices=ROOTS, default="balanced")
    p.add_argument("--modes", choices=["direct", "graph"], nargs="+", default=["direct", "graph"])
    p.add_argument("--scope", choices=["single", "span", "both"], default="both")
    p.add_argument("--ncu", action="store_true")
    a = p.parse_args()
    a.layers = a.layers or LAYERS[a.family]
    a.reference = a.reference or next(iter(MODELS[a.family]))
    if a.reference not in MODELS[a.family] or (a.policy == "adaptive" and a.base != "direct12"):
        p.error("Use a reference within the family and Direct12 for the adaptive control")
    if a.ncu:
        a.label = 0
        if len(a.seeds) != 1:
            p.error("Specify a single --seeds value for Nsight")
        a.scope = "single"
        a.modes = ["direct"]
    for req in a.rows:
        counts = list(map(int, req.split(",")))
        if len(counts) not in (1, 2) or min(counts) < 1 or max(counts) > 8:
            p.error("Invalid rows")
    if a.scope != "single" and tuple(a.groups) != PROJECTIONS:
        p.error("A span requires qkv o gate_up down, in that order")
    a.index = json.loads(a.manifest.read_text())
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    engine = Engine(a.build, 1)
    plugin = Plugin(a.run)
    print(
        torch.cuda.get_device_name(),
        torch.__version__,
        torch.version.cuda,
        engine.lib.gs_blas_version(),
    )

    def test(items, seed):
        modes = list(a.modes)
        random.Random(seed).shuffle(modes)
        for mode in modes:
            rows = []
            for v in items:
                row = []
                for e in v:
                    row.append(
                        {
                            "fn": e["fn"],
                            "graph": e["graph"],
                            "record": dict(e["record"], us=[], mode=mode),
                        }
                    )
                for ent in row:
                    ent["record"].update(policy=a.policy, reference=a.reference, base_policy=a.base)
                rows.append(row)
            a.direct = mode == "direct"
            measure(a, rows, seed, out)

    # Nsight application replay repeats the label pass in the same private directory.
    with a.out.open("w" if a.ncu else "x") as out, torch.cuda.stream(torch.cuda.Stream()):
        for model in a.targets:
            name = model if model in MODELS[a.family] else a.family + "-" + model
            if name == a.reference or name not in MODELS[a.family]:
                p.error("Choose a distinct target model")
            data = {g: [prepare(a, engine, plugin, name, i, g) for i in a.layers] for g in a.groups}
            for seed in a.seeds:
                for req in a.rows:
                    items = [
                        [
                            entries(engine, prepared, name, layer, g, req, seed)
                            for layer, prepared in zip(a.layers, data[g])
                        ]
                        for g in a.groups
                    ]
                    if a.scope != "span":
                        for group in items:
                            test(group, seed)
                    if a.scope != "single":
                        test([chain(v) for v in zip(*items)], seed)
                    del items
            del data
    print("FINISHED", a.out)


if __name__ == "__main__":
    main()
