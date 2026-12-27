"""Read only data from verified Qwen3-8B safetensors. No model code is executed."""

import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("Q8_SURVEY", Path(__file__).resolve().parent))
OLD = Path(os.environ.get("Q8_EXISTING", Path.home() / "mfs/zipllm-gksm-20261203/weights"))
GROUPS = {"qkv": ("q", "k", "v"), "o": ("o",), "gate_up": ("gate", "up"), "down": ("down",)}


def keys(i, g):
    p = "mlp" if g in ("gate_up", "down") else "self_attn"
    return [f"model.layers.{i}.{p}.{z}_proj.weight" for z in GROUPS[g]]


def shapes():
    result = {
        "model.embed_tokens.weight": (151936, 4096),
        "lm_head.weight": (151936, 4096),
        "model.norm.weight": (4096,),
    }
    widths = {"q": 4096, "k": 1024, "v": 1024, "o": 4096, "gate": 12288, "up": 12288, "down": 4096}
    for i in range(36):
        for g in GROUPS:
            for k, t in zip(keys(i, g), GROUPS[g]):
                result[k] = (widths[t], 12288 if t == "down" else 4096)
        for k, n in [
            ("input_layernorm", 4096),
            ("post_attention_layernorm", 4096),
            ("self_attn.q_norm", 128),
            ("self_attn.k_norm", 128),
        ]:
            result[f"model.layers.{i}.{k}.weight"] = (n,)
    return result


def load(root, files=None):
    expected = shapes()
    found = {}
    for path in (
        sorted(root.glob("model*.safetensors"))
        if files is None
        else [root / x for x in sorted(files)]
    ):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 10000000:
                raise ValueError(path)
            h = json.loads(f.read(length))
            h.pop("__metadata__", None)
        data = np.memmap(path, mode="r", offset=8 + length, dtype="<u2")
        pos = 0
        for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            shape = expected.get(k)
            if (
                k in found
                or v["dtype"] != "BF16"
                or shape != tuple(v["shape"])
                or v["data_offsets"] != [pos, pos + math.prod(shape) * 2]
            ):
                raise ValueError((path, k, v))
            found[k] = data[pos // 2 : pos // 2 + math.prod(shape)].reshape(shape)
            pos += math.prod(shape) * 2
        if pos != data.nbytes:
            raise ValueError(path)
    if expected.keys() != found.keys():
        raise ValueError((root, "missing keys"))
    return found


def tensors(name):
    if name == "test":
        return load(OLD / "qwen3-guard")
    if name == "base":
        return load(OLD / "qwen3")
    meta = json.loads((ROOT / "ready" / (name + ".json")).read_text())
    return load(ROOT / "work" / name, meta["shards"])


def mat(d, i, g):
    x = [d[k] for k in keys(i, g)]
    return x[0] if len(x) == 1 else np.concatenate(x, axis=0)


def pairs(name):
    base, target = tensors("base"), tensors(name)
    for i in range(36):
        for g in GROUPS:
            yield name, i, g, mat(base, i, g), mat(target, i, g)


if __name__ == "__main__":
    for name in ("base", "test"):
        t = tensors(name)
        print(name, len(t), sum(x.size for x in t.values()))
    print(next(pairs("test"))[3].shape)
