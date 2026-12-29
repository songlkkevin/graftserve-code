"""Collect only Hub metadata and static documentation. Does not fetch weights."""

import csv
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from sample import BASE

folder = Path("metadata")
folder.mkdir(exist_ok=True)
fields = [
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
]


def cache(path, url):
    if not path.exists():
        for n in range(6):
            try:
                response = requests.get(url, timeout=45)
            except (requests.Timeout, requests.ConnectionError):
                if n == 5:
                    raise
                time.sleep(2 + n)
                continue
            if response.status_code == 200:
                path.write_bytes(response.content)
                break
            print(path, response.status_code, flush=True)
            if n == 5 or response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
            time.sleep(int(response.headers.get("Retry-After", 8 + n * 3)))
    return path.read_bytes()


def one(r):
    name = (
        f"a{int(r['author_rank']):02d}_{r['repo_rank']}"
        if r["author_rank"] is not None
        else "supplement"
    )
    repo, sha = r["repo"], r["revision"]
    api = f"https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true"
    info = json.loads(cache(folder / (name + ".info"), api))
    assert info["sha"] == sha
    assert info["safetensors"]["parameters"] == {"BF16": 32762123264}
    assert info["cardData"]["base_model"] in [BASE, [BASE]]
    files = {x["rfilename"]: x for x in info["siblings"]}
    url = f"https://huggingface.co/{repo}/raw/{sha}/"
    blobs = {}
    for key, ext in [
        ("README.md", ".md"),
        ("config.json", ".cfg"),
        ("trainer_state.json", ".state"),
        ("model.safetensors.index.json", ".index"),
    ]:
        if key in files and files[key]["size"] <= 5_000_000:
            blobs[key] = cache(folder / (name + ext), url + key)
    cfg = json.loads(blobs["config.json"])
    card = blobs["README.md"]
    assert tuple(cfg[k] for k in fields) == (
        "qwen3",
        5120,
        64,
        25600,
        64,
        8,
        128,
        151936,
    )
    assert cfg.get("torch_dtype", cfg.get("dtype")) == "bfloat16"
    assert "quantization_config" not in cfg
    shards = {
        f: {"sha256": v["lfs"]["sha256"], "size": v["size"]}
        for f, v in files.items()
        if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f)
    }
    assert sum(x["size"] for x in shards.values()) in range(65524246528, 65526246528)
    assert all(re.fullmatch("[0-9a-f]{64}", x["sha256"]) for x in shards.values())
    assert BASE.encode() in card
    if r["author_rank"] is not None:
        assert b"- full" in card and b"- llama-factory" in card
    else:
        assert b"Full fine-tune of [Qwen/Qwen3-32B]" in card
        assert b"Full fine-tune (no LoRA)" in card
    index = json.loads(blobs["model.safetensors.index.json"])
    assert set(index["weight_map"].values()) == set(shards)
    assert index["metadata"]["total_size"] == 65524246528
    t = json.loads(blobs.get("trainer_state.json", b"{}"))
    d = {
        **r,
        "shards": shards,
        "config": cfg,
        "card_sha256": hashlib.sha256(card).hexdigest(),
        "source": f"https://huggingface.co/{repo}/blob/{sha}/README.md",
        "trainer_state": {
            k: t.get(k)
            for k in (
                "epoch",
                "global_step",
                "max_steps",
                "train_batch_size",
                "total_flos",
            )
        },
        "metadata_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()},
    }
    (folder / (name + ".json")).write_text(json.dumps(d, indent=2))
    print(
        name, repo, len(shards), t.get("global_step"), t.get("total_flos"), flush=True
    )
    return d


if __name__ == "__main__":
    with open("frame.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["repo_rank"] == "1"]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, rows))
