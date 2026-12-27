"""H20 Decode with two active inputs. Tune once per size and freeze four schedules."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from base import encode_base
from baselines.reference import dense_reference
from bench import Chain, Direct, exact
from benchmarks.bench import capture, check_output, time_graphs
from benchmarks.layers import GROUPS as SEED_ORDER
from benchmarks.metrics import summary
from decode.dispatch import Engine, bf16
from device import Bank, SharedBase, library
from grades import TierCodec
from layout import GROUPS, matrix, shape, specialization, test_layers

REQUESTS = ("1", "2", "4", "8", "1,8", "8,1")


class Codec(TierCodec):
    name = "abc"
    fields = tuple(range(32))


def digest(a):
    return hashlib.sha256(a).hexdigest()


def load(folder, size, layer, group):
    ready = json.loads((folder / "ready.json").read_text())
    arrays = {}
    for part in GROUPS[group]:
        key = f"{layer}.{part}"
        a = np.fromfile(folder / (key + ".bf16"), dtype="<u2").reshape(shape(size, part))
        if digest(a) != ready[key]:
            raise ValueError(("bad slice", folder, key))
        arrays[key] = a
    return matrix(arrays, layer, group)


def prepare(args, codec, lib, layer, group):
    root, target = [
        load(args.root / "weights" / name, args.size, layer, group)
        for name in ("base", args.model)
    ]
    stream, stats = codec.pack(root, target)
    if not np.array_equal(codec.unpack(root, stream), target):
        raise ValueError(("CPU round trip", layer, group))
    code = specialization(stats)
    packed = encode_base(None, None, root, "bf16")
    base = SharedBase(root, "bf16", torch.from_numpy(packed).cuda())
    bank = Bank(lib, base, stream, lut=(f"c{code}", stats))
    bank.tag = (2 << 8) | code
    if digest(bank.target.cpu().numpy()) != bank.delta_sha256:
        raise ValueError(("GPU stream SHA-256", layer, group))
    weights = [bf16(a) for a in (root, target)]
    exact(bank.restore(), weights, "GPU restore")
    meta = dict(
        size=args.size, model=args.model, layer=layer, group=group,
        root_sha256=digest(root), target_sha256=digest(target),
        stream_sha256=bank.delta_sha256, delta_sha256=bank.delta_sha256,
        n=root.shape[0], d=root.shape[1], base=bank.base.numel(), delta=bank.target.numel(),
        storage="bf16", fmt=bank.format, code=code,
    )
    print("verified", layer, group, code, round(8 * meta["delta"] / root.size, 4))
    return weights, bank, meta


def entries(eng, prepared, req, seed, schedules):
    weights, bank, meta = prepared
    n, d = bank.shape
    rows = list(map(int, req.split(",")))
    if len(rows) == 1:
        rows *= 2
    xseed = seed + 100003 * list(SEED_ORDER).index(meta["group"]) + 101 * meta["layer"]
    generator = torch.Generator(device="cuda").manual_seed(xseed)
    x = [torch.randn(m, d, device="cuda", dtype=torch.bfloat16, generator=generator) for m in rows]
    refs = [a.float() @ w.float().T for a, w in zip(x, weights)]
    io = 2 * sum(rows) * (n + d)
    commands = [("cublas", None, eng.dense(weights, x, cublas=True), 4 * n * d)]
    for schedule in schedules:
        # Command copies the tag before launch and owns its own split workspace.
        bank.tag = (schedule << 16) | (2 << 8) | meta["code"]
        commands.append(("c", schedule, bank.prepare_decode(x), bank.size))
    result = []
    for method, schedule, cmd, size in commands:
        graph = capture(cmd)
        direct = [y.clone() for y in cmd.out]
        for y in cmd.out:
            y.fill_(float("nan"))
        graph.replay()
        exact(cmd.out, direct, "direct / graph")
        rel, peak = check_output(cmd.out, refs)
        if method == "c":
            oracle = dense_reference(eng, weights, x, cmd.parts)()
            exact(cmd.out, oracle, "C / same-order dense MMA")
        record = dict(
            meta, method=method, schedule=schedule, req=req, seed=seed, xseed=xseed,
            q=size + io, qref=4 * n * d + io, scratch=cmd.scratch, parts=cmd.parts,
            maxrel=rel, maxabs=peak,
        )
        result.append(dict(fn=cmd, graph=graph, record=record))
    saved = [a.clone() for a in x]
    for a in x:
        a.zero_()
    for e in result:
        e["graph"].replay()
        if any(torch.count_nonzero(y).item() for y in e["fn"].out):
            raise ValueError("Graph did not read updated activations")
    for a, original in zip(x, saved):
        a.copy_(original)
    for e in result:
        e["graph"].replay()
    return result


def span(segments):
    result = []
    for method in zip(*segments):
        calls = Chain([e["fn"] for e in method])
        refs = [y.clone() for y in calls.out]
        graph = capture(calls)
        for y in calls.out:
            y.fill_(float("nan"))
        graph.replay()
        exact(calls.out, refs, "span / isolated")
        rows = [e["record"] for e in method]
        r = dict(rows[0], group="span", n=sum(a["n"] * a["d"] for a in rows), d=1)
        for key in ("base", "delta", "q", "qref", "scratch"):
            r[key] = sum(a[key] for a in rows)
        for key in ("maxrel", "maxabs"):
            r[key] = max(a[key] for a in rows)
        for key in ("root_sha256", "target_sha256", "stream_sha256", "delta_sha256",
                    "fmt", "code", "xseed", "parts", "schedule"):
            if r[key] is not None:
                r[key] = ",".join(str(a[key]) for a in rows)
        result.append(dict(fn=calls, graph=graph, record=r))
    return result


def measure(args, layers, out, scores):
    modes = ["direct", "graph"]
    random.Random(args.seed).shuffle(modes)
    for mode in modes:
        batch = [
            dict(graph=Direct(e["fn"]) if mode == "direct" else e["graph"],
                 record=dict(e["record"], mode=mode, us=[]))
            for layer in layers for e in layer
        ]
        time_graphs(batch, args.warmup, args.samples, args.seed, len(layers))
        for i, entry in enumerate(batch):
            r = entry["record"]
            if i % len(layers[0]) == 0:
                ref = r["us"]
            r.update(summary(ref, r["us"], r["qref"], r["q"]))
            r["ns"] = [round(t * 1000) for t in r.pop("us")]
            if args.tune and r["method"] == "c":
                scores[r["group"]][r["schedule"]] += r["p50_us"]
            out.write(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
        out.flush()
        print(r["req"], r["group"], mode, round(r["speedup"], 3), round(r["eta"], 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=[14, 32])
    p.add_argument("model")
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--seed", type=int, default=27119)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--tune", action="store_true")
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--warmup", type=int, default=14)
    p.add_argument("--samples", type=int, default=71)
    args = p.parse_args()
    args.root = Path("scale") / str(args.size)
    if args.tune:
        if args.schedule.exists():
            p.error("A schedule already exists")
        args.output = args.output or args.schedule.with_suffix(".tune.jsonl")
        schedules = {g: (0, 1) for g in GROUPS}
    else:
        if not args.output:
            p.error("--output is required for measurement")
        plan = json.loads(args.schedule.read_text())
        if set(plan) != set(GROUPS) or any(s not in (0, 1) for s in plan.values()):
            p.error("Invalid frozen schedule")
        schedules = {g: (plan[g],) for g in GROUPS}
    if torch.cuda.device_count() != 1 or "H20" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected a single isolated H20")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    eng = Engine(args.build, 1)
    print(os.environ.get("CUDA_VISIBLE_DEVICES"), torch.cuda.get_device_properties(0),
          torch.__version__, torch.version.cuda, eng.lib.gs_blas_version())
    codec = Codec(Path("scale/codec.so"))
    lib = library(Path("scale/gpu.so"))
    scores = {g: [0.0, 0.0] for g in GROUPS}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out, torch.cuda.stream(torch.cuda.Stream()):
        data = {g: [prepare(args, codec, lib, i, g) for i in test_layers(args.size)] for g in GROUPS}
        for req in REQUESTS:
            items = []
            for g in GROUPS:
                layers = [entries(eng, a, req, args.seed, schedules[g]) for a in data[g]]
                if args.tune or args.isolated:
                    measure(args, layers, out, scores)
                items.append(layers)
            if not args.tune:
                measure(args, [span(v) for v in zip(*items)], out, scores)
            del items
    if args.tune:
        plan = {g: int(b < a) for g, (a, b) in scores.items()}
        args.schedule.parent.mkdir(parents=True, exist_ok=True)
        with args.schedule.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
        print("tuning", scores, plan)
    print("FINISHED", args.output)


if __name__ == "__main__":
    main()
