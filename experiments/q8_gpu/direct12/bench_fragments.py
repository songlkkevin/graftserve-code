"""Direct12 plus one enabled delta, with matched direct and CUDA Graph cuBLAS."""

import argparse
import json
import os
from pathlib import Path

import measure as m
import numpy as np
import torch
from benchmarks.layers import matrix
from delta import Codec
from fragments import encode
from words import pack_root, unzip_tags, zip_tags

MODELS = tuple(f"s{i:02}" for i in range(2, 11))


class Fixed:
    """Keep the device tag fixed while measure.entries enumerates its schedule list."""

    def __init__(self, bank):
        self.bank = bank
        self.shape = bank.shape
        self.size = bank.size

    def prepare_decode(self, x):
        if self.tag >> 16 != 0:
            raise ValueError("No timing-based selection allowed")
        return self.bank.prepare_decode(x)

    def verify(self, meta):
        for t, name in (
            (self.bank.base, "stream_sha256"),
            (self.bank.target, "delta_sha256"),
        ):
            if m.digest(t.cpu().numpy()) != meta[name]:
                raise ValueError(
                    ("device contents", meta["model"], meta["layer"], name)
                )


def encode_delta(codec, flat, a, target, mode):
    if flat is not None:
        from flat import NoFit, tag

        try:
            data, stats = flat.pack(a, target, 0)
        except NoFit:
            pass
        else:
            if tag(stats) not in (2, 12) or not np.array_equal(
                flat.unpack(a, data), target
            ):
                raise ValueError("Invalid C stream")
            width = int(stats[0])
            # A shifted root and a 9-bit table do not fit in shared memory at H=8.
            if width == 8 or (mode & 3) != 2:
                return data, 16 + (width - 8) * 4 + (mode & 3), f"paired{width}"
    delta = codec.pack(a, target, "u8s")
    if not np.array_equal(codec.unpack(a, delta), target):
        raise ValueError("Invalid U8S stream")
    if mode & 8:
        z = zip_tags(delta, a.size)
        if not np.array_equal(delta, unzip_tags(z, a.size)):
            raise ValueError("zip inverse")
        return z, mode, "zip"
    return delta, mode, "u8s"


def pair(lib, codec, base, model, target, layer, g, flat=None):
    source, mode, root_sha, packed_sha, weight = base
    delta, mode, fmt = encode_delta(codec, flat, source.source, target, mode)
    # Pass the complete stream starting at the header for every format.
    bank = m.Bank(lib, source, delta, adaptive=True)
    bank.tag = mode
    frozen = Fixed(bank)
    weights = [weight, m.bf16(target)]
    meta = {
        "size": 8,
        "model": model,
        "group": g,
        "layer": layer,
        "n": bank.shape[0],
        "d": bank.shape[1],
        "root_sha256": root_sha,
        "target_sha256": m.digest(target),
        "stream_sha256": packed_sha,
        "delta_sha256": m.digest(delta),
        "storage": source.mode,
        "fmt": fmt,
        "code": mode,
        "base": bank.base.numel(),
        "delta": bank.target.numel(),
    }
    frozen.verify(meta)
    m.exact(bank.restore(), weights, ("GPU restore", model, layer, g))
    print("verified", model, layer, g, mode, meta["base"], meta["delta"])
    return weights, frozen, meta


def run(args, engine, data, file):
    for seed in args.seeds:
        args.seed = seed
        for req in args.rows:
            items = []
            for group in m.GROUPS:
                layers = [
                    m.entries(engine, item, req, seed, [0]) for item in data[group]
                ]
                if seed == args.seeds[0] and not args.span_only:
                    m.measure(args, layers, file, None)
                items.append(layers)
            spans = [m.span(segments) for segments in zip(*items)]
            m.measure(args, spans, file, None)
    for group in data.values():
        for _, launch, meta in group:
            launch.verify(meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--native", type=Path, default=Path("g109/build/native.so"))
    p.add_argument("--build", type=Path, default=Path("build"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--full", type=Path, help="fullidx.json with Qwen3-8B and S02")
    p.add_argument(
        "--layout",
        choices=["tiles", "words", "mixed14", "cyclic", "compact"],
        default="tiles",
    )
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[27119, 89333])
    p.add_argument("--rows", nargs="+", default=list(m.REQUESTS))
    p.add_argument("--samples", type=int, default=71)
    p.add_argument("--warmup", type=int, default=14)
    p.add_argument("--span-only", action="store_true")
    p.set_defaults(tune=False)
    args = p.parse_args()
    if torch.cuda.device_count() != 1 or "H20" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one isolated H20")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    engine = m.Engine(args.build, 1)
    print(
        os.environ["CUDA_VISIBLE_DEVICES"],
        torch.cuda.get_device_properties(0),
        torch.__version__,
        torch.version.cuda,
        engine.lib.gs_blas_version(),
    )
    print("args", args)
    lib = m.library(args.lib)
    codec = Codec(args.native)
    flat = None
    if args.layout == "compact":
        from flat import Flat

        flat = Flat(args.lib.with_name("flat.so"))
    index = json.loads(Path("slices.json").read_text())
    catalog = json.loads(Path("abc_slices.json").read_text())
    index.update({k: v[2] for k, v in catalog.items()})
    layers = [0, 18, 35]
    if args.full:
        info = json.loads(args.full.read_text())
        if (
            set(info) != {"qwen3", "s02"}
            or info["s02"][:2] != catalog["s02"][:2]
            or info["qwen3"][:2]
            != ["Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"]
        ):
            raise ValueError("Different base or fine-tune revision")
        index.update({k: v[2] for k, v in info.items()})
        layers = list(range(36))
        args.models = ["s02"]
    args.output.mkdir()
    with torch.cuda.stream(torch.cuda.Stream()):
        for start in range(0, len(layers), 3):
            chunk = layers[start : start + 3]
            bases = {}
            for i in chunk:
                for g in m.GROUPS:
                    a = matrix(Path("weights/qwen3"), index["qwen3"], i, g)
                    if args.layout == "tiles":
                        stream, mode = encode(engine.packer, a)
                    else:
                        stream, mode = pack_root(
                            engine.packer,
                            a,
                            args.layout == "mixed14",
                            cyclic=args.layout in ("cyclic", "compact"),
                        )
                        mode |= 8
                    storage = "mixed14" if args.layout == "mixed14" else "direct12"
                    root = m.SharedBase(a, storage, torch.from_numpy(stream).cuda())
                    bases[i, g] = root, mode, m.digest(a), m.digest(stream), m.bf16(a)
            for model in args.models:
                with (args.output / f"{model}-{start:02}.jsonl").open("x") as out:
                    data = {g: [] for g in m.GROUPS}
                    for g in m.GROUPS:
                        for i in chunk:
                            b = matrix(Path("weights") / model, index[model], i, g)
                            data[g].append(
                                pair(lib, codec, bases[i, g], model, b, i, g, flat)
                            )
                    run(args, engine, data, out)
                    print("COMPLETE", model, start, flush=True)
                    del data
    print("DONE", args.output)


if __name__ == "__main__":
    main()
