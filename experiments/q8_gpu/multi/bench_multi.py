"""Paired cuBLAS / C Decode timings on a single resident bank per projection."""

import argparse
import itertools
import json
import os
from pathlib import Path

from bank_multi import U8S, Bank, digest, slots

GROUPS = ("qkv", "o", "gate_up", "down")
KIND_CODES = {
    "b0": (30,),
    "b1": (31,),
    "b2c": (33,),
    "frozen": (34,),
    "private": (35,),
    "pair": (36, 37),
    "pair8": (36,),
    "pair10": (37,),
}
PAIR_BITS = {"pair": 0, "pair8": 8, "pair10": 10}

MODELS = tuple(f"s{i:02}" for i in range(2, 11))


def requests(cases):
    variants = [
        "".join(p) for k in (2, 3, 4) for p in itertools.combinations("1234", k)
    ]
    base = ["0" + c for c in variants]
    named = {"base": base, "variants": variants, "all": base + variants}
    result = [case for key in cases for case in named.get(key, (key,))]
    if len(set(result)) != len(result):
        raise ValueError("Repeated active set")
    for case in result:
        slots(map(int, case))
    return result


def row_counts(req, k):
    rows = list(map(int, req.split(",")))
    if len(rows) == 1:
        rows *= k
    elif len(rows) == 2:
        rows = [rows[0]] + rows[1:] * (k - 1)
    if len(rows) != k or any(not 1 <= r <= 8 for r in rows):
        raise ValueError(f"Invalid row counts {req} for {k} inputs")
    return rows


def permutation_probes(gate_only):
    """Independent order checks. The Gate/Up pilots always have a live root."""
    if gate_only:
        # Reverse the variants and present the root at a noncanonical
        # position. No call can reassign weights to the selected slots.
        for i, canonical in enumerate(requests(["base"])):
            rev = canonical[:0:-1]
            gap = 1 + (i % len(rev))
            case = rev[:gap] + "0" + rev[gap:]
            yield case, ("1", "8", "1,8", "8,1")
    else:
        for case in ("031", "140", "3204", "43120", "42", "314", "4312", "01"):
            yield case, ("1", "2", "4", "8", "1,8", "8,1")


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--codec", type=Path, default=Path("experiments/q8_gpu/c/codec.so"))
    p.add_argument("--u8s-slots", nargs="+", type=int, choices=(1, 2, 3, 4), default=[])
    p.add_argument(
        "--half", type=Path, help="Half packet codec for all slots except explicit U8S"
    )
    p.add_argument(
        "--raw-first", action="store_true", help="Try raw-only Half before signed Half"
    )
    p.add_argument(
        "--check-permutations",
        action="store_true",
        help="Probe mixed order on the same bank before collecting events",
    )
    p.add_argument(
        "--hot4", type=Path, help="Hot4, HotLow, HotShare or PairBook codec library"
    )
    p.add_argument("--kind", choices=tuple(KIND_CODES), default="b0")
    p.add_argument("--if-smaller", action="store_true")
    p.add_argument("--nib", type=Path, help="Four-value nibble codec")
    p.add_argument(
        "--quad",
        choices=(20, 21, 22, 23, 24, 25, 26, 27, 38, 39, 40),
        type=int,
        default=20,
    )
    p.add_argument("--zip-u8s", action="store_true")
    p.add_argument(
        "--direct12",
        action="store_true",
        help="Cyclic root and four lane-interleaved U8S streams",
    )
    p.add_argument(
        "--direct12-c",
        action="store_true",
        help="Cyclic Direct12 and four original C streams",
    )
    p.add_argument(
        "--mapped-c",
        type=Path,
        help="Mapped C packer with per-matrix native C fallback",
    )
    p.add_argument("--native", type=Path, default=Path("g109/build/native.so"))
    p.add_argument("--manifest", type=Path, default=Path("cd12manifest.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--models", nargs=4, choices=MODELS, default=["s02", "s03", "s07", "s09"]
    )
    p.add_argument(
        "--cases",
        nargs="+",
        default=["all"],
        help="all, base, variants or slot strings",
    )
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    p.add_argument("--layers", nargs="+", type=int, default=[0, 18, 35])
    p.add_argument("--rows", nargs="+", default=["1", "2", "4", "8", "1,8", "8,1"])
    p.add_argument("--tags", nargs="+", type=int, default=[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[27119, 89333])
    p.add_argument("--warmup", type=int, default=14)
    p.add_argument("--samples", type=int, default=71)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument(
        "--profile",
        action="store_true",
        help="Place one launch inside CUDA profiler markers",
    )
    mode.add_argument("--span-only", action="store_true")
    mode.add_argument("--isolated-only", action="store_true")
    p.add_argument(
        "--book", type=Path, help="Frozen dictionary for formats 34, 36 or 37"
    )
    args = p.parse_args()
    if args.mapped_c:
        args.direct12_c = True
    if args.direct12_c:
        if (
            args.direct12
            or args.zip_u8s
            or args.u8s_slots
            or args.hot4
            or args.half
            or args.nib
        ):
            p.error("Direct12+C requires the C family of streams")
        args.direct12 = True
    elif args.direct12:
        if (
            args.hot4
            or args.half
            or args.nib
            or (args.u8s_slots and set(args.u8s_slots) != set(range(1, 5)))
        ):
            p.error("--direct12 requires all four paired U8S streams")
        args.zip_u8s = True
        args.u8s_slots = [1, 2, 3, 4]
    if (args.kind == "frozen" or args.kind in PAIR_BITS) != bool(args.book):
        p.error("--book is required only for frozen, pair, pair8 and pair10")
    for name in ("models", "groups", "layers", "rows", "tags", "seeds", "u8s_slots"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            p.error("Duplicate " + name)
    if (args.if_smaller or args.kind != "b0") and not args.hot4:
        p.error("--if-smaller and low-bit kinds require --hot4")
    if args.hot4 and (args.nib or args.half or args.zip_u8s):
        p.error("Hot4 only supports native U8S fallback")
    if args.nib and (args.half or args.zip_u8s):
        p.error("Nibble streams cannot be combined with Half or zipped U8S")
    if args.raw_first and not args.half:
        p.error("--raw-first requires --half")
    if args.zip_u8s and args.half:
        p.error("Half requires native U8S order")
    if args.zip_u8s and not args.u8s_slots:
        p.error("--zip-u8s requires --u8s-slots")
    if args.samples <= 0 or args.warmup < 0:
        p.error("Expected positive samples and nonnegative warmup")
    if args.span_only and args.groups != list(GROUPS):
        p.error("--span-only requires all four projections in QKV/O/Gate+Up/Down order")
    if set(args.groups) == set(GROUPS) and not args.isolated_only:
        args.groups = list(GROUPS)
    try:
        args.cases = requests(args.cases)
        for case in args.cases:
            for req in args.rows:
                row_counts(req, len(case))
    except ValueError as exc:
        p.error(str(exc))
    args.tune = False
    return args


def prepare(args, m, torch):
    from benchmarks.layers import matrix

    codec, lib = m.Codec(args.codec), m.library(args.lib)
    mapped = None
    if args.mapped_c:
        from mapped import Mapped

        mapped = Mapped(args.mapped_c)
    root_packer = None
    if args.direct12:
        from codec.packing import Packer

        root_packer = Packer(args.build / "pack.so")
    encoders = {slot: U8S(args.native, args.zip_u8s) for slot in args.u8s_slots}
    if args.hot4:
        if args.kind == "b0":
            from hot4 import Hot4

            picker = Hot4(args.hot4, U8S(args.native), fallback=args.if_smaller)
        elif args.kind in PAIR_BITS:
            from pairbook import Pair, load_book, verify_bank

            picker = Pair(
                args.hot4,
                U8S(args.native),
                fallback=args.if_smaller,
                book=load_book(args.book),
                bits=PAIR_BITS[args.kind],
            )
        elif args.kind in ("frozen", "private"):
            from hotshare import HotShare, load_book, verify_bank

            picker = HotShare(
                args.hot4,
                U8S(args.native),
                fallback=args.if_smaller,
                book=load_book(args.book) if args.book else None,
            )
        else:
            from hotlow import HotLow

            picker = HotLow(
                args.hot4, U8S(args.native), fallback=args.if_smaller, mode=args.kind
            )
        for slot in range(1, 5):
            encoders.setdefault(slot, picker)
    if args.half:
        from half import Half

        picker = Half(args.half, U8S(args.native), args.raw_first)
        for slot in range(1, 5):
            encoders.setdefault(slot, picker)
    if args.nib:

        class Quad:
            def __init__(self):
                self.impl = m.Codec(args.nib)

            def pack(self, root, target):
                data = self.impl.pack(root, target, args.quad)[0]
                if args.quad in (38, 39, 40):
                    from quad import validate

                    validate(data, root.shape, args.quad)
                return data, args.quad

            def unpack(self, root, data):
                return self.impl.unpack(root, data)

        picker = Quad()
        for slot in range(1, 5):
            encoders.setdefault(slot, picker)
    index = json.loads(Path("slices.json").read_text())
    index.update(
        {k: v[2] for k, v in json.loads(Path("abc_slices.json").read_text()).items()}
    )
    if args.nib and args.quad in (38, 39, 40):
        from quad import fit

        fit(
            picker.impl.lib,
            *(
                matrix(Path("weights") / name, index[name], 18, "gate_up")
                for name in ("qwen3", "s02")
            ),
        )
    expected = json.loads(args.manifest.read_text())
    data = {}
    audit = []
    for g in args.groups:
        data[g] = []
        for layer in args.layers:
            tensors = [
                matrix(Path("weights") / name, index[name], layer, g)
                for name in ["qwen3", *args.models]
            ]
            bank = Bank(
                lib,
                codec,
                tensors[0],
                tensors[1:],
                encoders=encoders,
                root_packer=root_packer,
                context_c=args.direct12_c,
                mapped=mapped,
            )
            if args.kind in ("frozen", "private") or args.kind in PAIR_BITS:
                verify_bank(bank)
            for i, model in enumerate(args.models, 1):
                key = f"{model}.{layer}.{g}"
                if (
                    i not in encoders
                    and not (
                        mapped is not None
                        and bank.codes[i] in (208, 209, 211, 213, 215)
                    )
                    and [bank.sizes[i], bank.hashes[i]] != expected[key][1:]
                ):
                    raise ValueError(("C stream differs from frozen manifest", key))
            weights = [m.bf16(t) for t in tensors]
            audit.append(
                {
                    "layer": layer,
                    "group": g,
                    "shape": bank.shape,
                    "sizes": bank.sizes,
                    "codes": bank.codes,
                    "root_tag": bank.root_tag,
                    "addresses": bank.pointers,
                    "sha256": bank.hashes,
                    "dense_sha256": [digest(t) for t in tensors],
                }
            )
            del tensors
            data[g].append((bank, weights, layer, g))
            print("packed", layer, g, bank.codes, bank.sizes, flush=True)
    with args.output.with_suffix(".bank.json").open("x") as handle:
        json.dump(
            {
                "models": args.models,
                "direct12": args.direct12,
                "direct12_c": args.direct12_c,
                "mapped_c": digest(args.mapped_c.read_bytes())
                if args.mapped_c
                else None,
                "packer": digest((args.build / "pack.so").read_bytes())
                if args.direct12
                else None,
                "zip_u8s": args.zip_u8s,
                "u8s_slots": args.u8s_slots,
                "native": digest(args.native.read_bytes())
                if args.half or args.u8s_slots or args.hot4
                else None,
                "hot4": digest(args.hot4.read_bytes()) if args.hot4 else None,
                "book_sha": digest(args.book.read_bytes()) if args.book else None,
                "if_smaller": args.if_smaller,
                "kind": args.kind if args.hot4 else None,
                "nib": digest(args.nib.read_bytes()) if args.nib else None,
                "quad": args.quad if args.nib else None,
                "half": digest(args.half.read_bytes()) if args.half else None,
                "raw_first": args.raw_first,
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device": str(torch.cuda.get_device_properties(0)),
                "cublas": args.blas,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "manifest": digest(args.manifest.read_bytes()),
                "codec": digest(args.codec.read_bytes()),
                "lib": digest(args.lib.read_bytes()),
                "banks": audit,
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    return data


def inactive_probe(m, bank, ids, entries):
    """Perturb only inactive streams and restore their original bytes after replay."""
    unused = [bank.buffers[i][128:4224] for i in range(1, 5) if i not in ids]
    if not unused:
        return
    try:
        for lut in unused:
            lut.bitwise_not_()
        for item in entries[1:]:
            expected = [y.clone() for y in item["fn"].out]
            item["graph"].replay()
            m.exact(item["fn"].out, expected, "inactive LUT changed output")
    finally:
        for lut in unused:
            lut.bitwise_not_()


def entries(args, m, torch, eng, prepared, case, req, initial):
    bank, all_weights, layer, group = prepared
    ids = tuple(map(int, case))
    n, d = bank.shape
    k = len(ids)
    rows = row_counts(req, k)
    weights = [all_weights[i] for i in ids]
    if initial:
        for tag in args.tags:
            m.exact(
                bank.restore(ids, tag),
                weights,
                ("GPU restore", layer, group, case, tag),
            )
    xseed = args.seed + 100003 * list(m.SEED_ORDER).index(group) + 101 * layer
    gen = torch.Generator(device=bank.device).manual_seed(xseed)
    x = [
        torch.randn(r, d, device=bank.device, dtype=torch.bfloat16, generator=gen)
        for r in rows
    ]
    refs = [a.float() @ w.float().T for a, w in zip(x, weights)]
    meta = {
        "models": args.models,
        "layer": layer,
        "group": group,
        "n": n,
        "d": d,
        "ids": case,
        "active_base": 0 in ids,
        "k": k,
        "variants": k - int(0 in ids),
        "rows": rows,
        "req": req,
        "seed": args.seed,
        "xseed": xseed,
        "storage": "direct12" if bank.root_tag else "bf16",
        **bank.budget(ids, rows),
    }
    commands = [("cublas", None, eng.dense(weights, x, cublas=True))]
    commands.extend(
        ("c", tag, bank.prepare_decode(x, ids=ids, tag=tag)) for tag in args.tags
    )
    result = []
    oracles = {}
    for method, tag, cmd in commands:
        graph = m.capture(cmd)
        direct = [y.clone() for y in cmd.out]
        for y in cmd.out:
            y.fill_(float("nan"))
        graph.replay()
        m.exact(cmd.out, direct, "direct / graph")
        rel, peak = m.check_output(cmd.out, refs)
        if method == "c":
            if cmd.parts not in oracles:
                oracles[cmd.parts] = m.dense_reference(eng, weights, x, cmd.parts)()
            m.exact(
                cmd.out,
                oracles[cmd.parts],
                ("same-order dense MMA", case, req, group, tag),
            )
        rec = dict(
            meta,
            method=method,
            schedule=tag,
            scratch=cmd.scratch,
            parts=cmd.parts,
            kind=getattr(cmd, "kind", 0),
            shared=getattr(cmd, "shared", 0),
            maxrel=rel,
            maxabs=peak,
        )
        if method == "cublas":
            rec["q"] = rec["qref"]
        result.append({"fn": cmd, "graph": graph, "record": rec})
    if initial:
        inactive_probe(m, bank, ids, result)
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


def span(m, segments):
    """Capture four independent projections consecutively with their own inputs."""
    result = []
    for columns in zip(*segments):
        calls = m.Chain([e["fn"] for e in columns])
        refs = [y.clone() for y in calls.out]
        graph = m.capture(calls)
        for y in calls.out:
            y.fill_(float("nan"))
        graph.replay()
        m.exact(calls.out, refs, "span / isolated")
        rows = [e["record"] for e in columns]
        r = dict(rows[0], group="span", n=sum(t["n"] * t["d"] for t in rows), d=1)
        for key in ("base", "delta", "io", "resident", "q", "qref", "scratch"):
            r[key] = sum(t[key] for t in rows)
        for key in ("maxrel", "maxabs"):
            r[key] = max(t[key] for t in rows)
        for key in ("parts", "kind", "shared", "xseed"):
            r[key] = [t[key] for t in rows]
        result.append({"fn": calls, "graph": graph, "record": r})
    return result


def run(args, m, torch, eng, data, out, case, req):
    first = args.seed == args.seeds[0]
    initial = first and req == args.rows[0]
    combine = args.groups == list(GROUPS) and not (args.isolated_only or args.profile)
    print("request", args.seed, case, req, flush=True)
    items = []
    for g in args.groups:
        layers = [
            entries(args, m, torch, eng, item, case, req, initial) for item in data[g]
        ]
        if args.profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for layer in layers:
                for e in layer:
                    e["fn"]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        if args.profile or args.check_only:
            for layer in layers:
                for e in layer:
                    out.write(json.dumps(e["record"], allow_nan=False) + "\n")
            out.flush()
        elif not args.span_only and (first or not combine):
            m.measure(args, layers, out, None)
        if combine:
            items.append(layers)
    if combine:
        spans = [span(m, calls) for calls in zip(*items)]
        if not args.check_only:
            m.measure(args, spans, out, None)


def main():
    args = options()
    import measure as m
    import torch

    if torch.cuda.device_count() != 1 or "H20" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one isolated H20")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    eng = m.Engine(args.build, 1)
    args.blas = eng.lib.gs_blas_version()
    print(
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.get_device_properties(0),
        torch.__version__,
        torch.version.cuda,
        args.blas,
    )
    print("args", args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.with_suffix(".bank.json").exists():
        raise FileExistsError("Existing bank audit")
    with args.output.open("x") as out, torch.cuda.stream(torch.cuda.Stream()):
        data = prepare(args, m, torch)
        if args.check_permutations:
            args.seed = args.seeds[0]
            for case, heights in permutation_probes(bool(args.hot4)):
                for req in heights:
                    for g in args.groups:
                        for item in data[g]:
                            entries(args, m, torch, eng, item, case, req, req == "1")
            print("ORDER_CHECKED", flush=True)
        for seed in args.seeds:
            args.seed = seed
            for case in args.cases:
                for req in args.rows:
                    run(args, m, torch, eng, data, out, case, req)
        for layers in data.values():
            for bank, _, _, _ in layers:
                bank.verify()
    print("COMPLETE", args.output)


if __name__ == "__main__":
    main()
