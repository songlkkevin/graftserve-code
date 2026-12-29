"""Resolve metadata and check the provenance of a frozen Hub sample, before fetching weights."""

import csv
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

folder = Path("metadata")
folder.mkdir(exist_ok=True)


def get(url):
    for t in range(5):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if t == 4:
                raise
            time.sleep(2 + t)


def one(r):
    name = "a%02d_%s" % (int(r["author_rank"]), r["repo_rank"])
    repo, sha = r["repo"], r["revision"]
    info = get(f"https://huggingface.co/api/models/{repo}/revision/{sha}?blobs=true").json()
    assert info["sha"] == sha
    url = f"https://huggingface.co/{repo}/resolve/{sha}/"
    card = get(url + "README.md").content
    cfg = get(url + "config.json").json()
    (folder / (name + ".md")).write_bytes(card)
    assert (
        cfg["model_type"],
        cfg["hidden_size"],
        cfg["num_hidden_layers"],
        cfg["intermediate_size"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        cfg["vocab_size"],
    ) == ("qwen3", 4096, 36, 12288, 32, 8, 151936)
    files = {
        f["rfilename"]: {"sha256": f["lfs"]["sha256"], "size": f["size"]}
        for f in info["siblings"]
        if re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f["rfilename"])
    }
    assert sum(f["size"] for f in files.values()) in range(16381470720, 16383470720)
    assert all(re.fullmatch("[0-9a-f]{64}", f["sha256"]) for f in files.values())
    entry = dict(**r, shards=files, card_sha256=hashlib.sha256(card).hexdigest(), config=cfg)
    (folder / (name + ".json")).write_text(json.dumps(entry, indent=2))
    print(name, repo, len(files), " ".join(card.decode(errors="replace").split())[:242], flush=True)


if __name__ == "__main__":
    with open("frame.csv") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (
                r["author_rank"] + ":" + r["repo_rank"] in sys.argv[1:]
                if len(sys.argv) > 1
                else int(r["author_rank"]) <= 13 and r["repo_rank"] == "1"
            )
        ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, rows))
