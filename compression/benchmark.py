"""Round-trip the three BF16 delta formats on every directed pair in a family."""
import argparse
import csv
import ctypes as ct
import hashlib
import itertools
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
METHODS = ("t2_ans", "t2_c4", "bitx_ans")
SPECIAL = ("model.embed_tokens.weight", "lm_head.weight")


def expected_shapes(family):
    layers, intermediate, vocab = {"qwen3": (36, 12288, 151936), "llama": (32, 14336, 128256)}[family]
    layer = {
        "self_attn.q_proj": (4096, 4096), "self_attn.k_proj": (1024, 4096),
        "self_attn.v_proj": (1024, 4096), "self_attn.o_proj": (4096, 4096),
        "mlp.gate_proj": (intermediate, 4096), "mlp.up_proj": (intermediate, 4096),
        "mlp.down_proj": (4096, intermediate),
        "input_layernorm": (4096,), "post_attention_layernorm": (4096,),
    }
    if family == "qwen3":
        layer.update({"self_attn.q_norm": (128,), "self_attn.k_norm": (128,)})
    shapes = {f"model.layers.{i}.{k}.weight": s for i in range(layers) for k, s in layer.items()}
    shapes.update({k: (vocab, 4096) for k in SPECIAL})
    shapes["model.norm.weight"] = (4096,)
    return shapes


def load_shards(root, shards, shapes):
    """Read BF16 bit patterns without casting floats or changing the original files."""
    tensors = {}
    for name, meta in shards.items():
        path = root / name
        if path.stat().st_size != meta["size"]:
            raise ValueError(f"Unexpected file size: {path}")
        with path.open("rb") as src:
            digest = hashlib.sha256()
            for block in iter(lambda: src.read(8 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != meta["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
            if name == "pytorch_model.bin":
                # OpenScholar is a single torch.save archive. Never fall back to unrestricted load.
                import torch
                state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                for key, tensor in state.items():
                    if (key in tensors or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                            or tuple(tensor.shape) != shapes.get(key)):
                        raise ValueError(f"Invalid or duplicate BF16 tensor: {path}:{key}")
                    tensors[key] = tensor.view(torch.int16).numpy().view("<u2")
                continue
            src.seek(0)
            header_size = int.from_bytes(src.read(8), "little")
            if not 2 <= header_size <= min(100_000_000, meta["size"] - 8):
                raise ValueError(f"Invalid header length: {path}")
            header = json.loads(src.read(header_size))
            header.pop("__metadata__", None)
            data = np.memmap(src, mode="r", dtype="<u2", offset=8 + header_size)
            cursor = 0
            for key, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
                shape = tuple(entry["shape"])
                begin, end = entry["data_offsets"]
                if (key in tensors or shapes.get(key) != shape or entry["dtype"] != "BF16"
                        or begin != cursor or end != begin + 2 * math.prod(shape) or end > data.nbytes):
                    raise ValueError(f"Invalid, incompatible or duplicate BF16 tensor: {path}:{key}")
                tensors[key] = data[begin//2:end//2].reshape(shape)
                cursor = end
            if cursor != data.nbytes:
                raise ValueError(f"Unaccounted bytes in {path}")
    if tensors.keys() != shapes.keys():
        raise ValueError(f"Missing tensors under {root}: {sorted(shapes.keys() - tensors.keys())[:5]}")
    return tensors


class Codec:
    def __init__(self, library):
        self.fn = ct.CDLL(str(library.resolve())).measure
        self.fn.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_uint64))
        self.fn.restype = ct.c_int

    def measure(self, a, b):
        if a.shape != b.shape or a.dtype != "<u2" or b.dtype != "<u2" or not a.size:
            raise ValueError("Expected matching BF16 bit patterns")
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        sizes = (ct.c_uint64 * len(METHODS))()
        rc = self.fn(a.ctypes.data, b.ctypes.data, a.size, sizes)
        if rc:
            raise RuntimeError(f"Codec round trip failed ({rc})")
        return tuple(sizes)


def evaluate(models, shapes, codec, workers):
    edges = list(itertools.permutations(models, 2))
    matrices = [k for k, shape in shapes.items() if len(shape) == 2]
    matrices.sort(key=lambda k: -math.prod(shapes[k]))
    linear = sum(math.prod(shapes[k]) for k in matrices if k not in SPECIAL)
    total = sum(math.prod(s) for s in shapes.values())
    norms = sum(s[0] for s in shapes.values() if len(s) == 1)
    # Accumulate bytes, not per-matrix bpw. Raw BF16 norms occur once per target.
    whole_bytes = {p: [2 * norms] * len(METHODS) for p in edges}
    linear_bytes = {p: [0] * len(METHODS) for p in edges}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(codec.measure, models[a][k], models[b][k]): ((a, b), k)
                for k in matrices for a, b in edges}
        for done, job in enumerate(as_completed(jobs), 1):
            pair, key = jobs[job]
            for i, value in enumerate(job.result()):
                whole_bytes[pair][i] += value
                if key not in SPECIAL:
                    linear_bytes[pair][i] += value
            if done % 1000 == 0 or done == len(jobs):
                print(f"Verified {done}/{len(jobs)} matrices", file=sys.stderr, flush=True)

    for pair in edges:
        rates = [8 * n / total for n in whole_bytes[pair]] + [8 * n / linear for n in linear_bytes[pair]]
        yield (*pair, *rates)


def run(family, weights, codec, workers):
    shapes = expected_shapes(family)
    manifest = MODELS[family]

    def load(name):
        shards = manifest[name]["shards"]
        tensors = load_shards(weights / name, shards, shapes)
        print(f"Verified {name} ({len(shards)} shards)", file=sys.stderr, flush=True)
        return name, tensors

    with ThreadPoolExecutor(max_workers=workers) as pool:
        models = dict(pool.map(load, manifest))
    return list(evaluate(models, shapes, codec, workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    codec = Codec(args.library)
    rows = []
    for family in MODELS:
        for row in run(family, args.weights, codec, args.workers):
            rows.append((family, *row))
    tmp = args.output.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        columns = [f"{scope}_{method}_bpw" for scope in ("whole", "linear") for method in METHODS]
        out.writerow(["family", "reference", "target", *columns])
        out.writerows(rows)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
