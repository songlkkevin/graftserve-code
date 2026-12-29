"""Make a deterministic author-balanced sample frame, before reading any deltas."""

import csv
import hashlib
import json
import re
from pathlib import Path

BASE = "Qwen/Qwen3-8B"
OMIT = {
    "EleutherAI/qwen3-8b-djinnsdf-dolci",
    "Qwen/Qwen3Guard-Gen-8B",
    "open-thoughts/OpenThinkerAgent-8B-ColdStartSFTForRL",
    "shisa-ai/shisa-v2.1-qwen3-8b",
}
SEED = "20261225"


def rank(kind, x):
    return hashlib.sha256(f"{SEED}/{kind}/{x}".encode()).hexdigest()


def eligible(x):
    if (
        x.get("gated", True)
        or x["id"] in OMIT
        or x.get("safetensors", {}).get("parameters") != {"BF16": 8190735360}
    ):
        return False
    files = {s["rfilename"] for s in x["siblings"]}
    tags = x.get("tags", [])
    if not {"config.json", "README.md"} <= files or not any(
        re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", p) for p in files
    ):
        return False
    models = x.get("cardData", {}).get("base_model", [])
    if models not in [BASE, [BASE]] or "base_model:finetune:" + BASE not in tags:
        return False
    if (
        re.search(
            r"peft|lora|merge|adapter|abliterat|gguf|awq|gptq|quantiz",
            x["id"] + " " + " ".join(tags),
            re.I,
        )
        or "adapter_config.json" in files
    ):
        return False
    return ("llama-factory" in tags and "full" in tags) or any(
        re.fullmatch(r"full[- _]?(?:parameter[- _]?)?(?:fine[- _]?tun(?:e|ing)|ft|sft)", t, re.I)
        for t in tags
    )


def frame():
    pool = {
        x["id"]: x
        for file in sorted(Path("catalog").glob("page*.json"))
        for x in json.loads(file.read_text())[0]
    }
    print("Frozen unique IDs", len(pool))
    good = [x for x in pool.values() if eligible(x)]
    print(
        "Candidate models",
        len(good),
        "accounts",
        len({x["id"].split("/")[0].lower() for x in good}),
    )
    by_author = {}
    for x in good:
        by_author.setdefault(x["id"].split("/")[0].lower(), []).append(x)
    order = sorted(by_author, key=lambda a: rank("owner", a))
    rows = []
    for owner in order:
        for n, x in enumerate(sorted(by_author[owner], key=lambda x: rank("repo", x["id"]))):
            rows.append(
                dict(
                    author_rank=order.index(owner) + 1,
                    repo_rank=n + 1,
                    repo=x["id"],
                    revision=x["sha"],
                    evidence="|".join(
                        t
                        for t in x["tags"]
                        if t in ("llama-factory", "generated_from_trainer") or "full" in t.lower()
                    ),
                    downloads=x["downloads"],
                )
            )
    with open("frame.csv", "w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    for x in frame():
        if x["repo_rank"] == 1 and x["author_rank"] <= 18:
            print(x["author_rank"], x["repo"], x["evidence"])
