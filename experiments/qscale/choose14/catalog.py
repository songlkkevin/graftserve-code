"""Build author-level sampling frame from direct Qwen3-14B Hub metadata."""

import csv
import hashlib
import json
import re
import time
from pathlib import Path

import requests

BASE = "Qwen/Qwen3-14B"
PARENT = "base_model:finetune:" + BASE
SEED = "20261225"
FIELDS = ["safetensors", "tags", "sha", "downloads", "siblings", "cardData", "gated"]
FULL = re.compile(
    r"full[- _]?(?:parameter[- _]?)?(?:fine[- _]?tun(?:e|ing)|ft|sft)", re.IGNORECASE
)
EXCLUDED = re.compile(
    r"peft|lora|merge|adapter|abliterat|gguf|awq|gptq|quantiz", re.IGNORECASE
)


def get(session, url, **kwargs):
    for attempt in range(6):
        resp = session.get(url, timeout=45, **kwargs)
        if resp.status_code != 429 and resp.status_code < 500:
            resp.raise_for_status()
            return resp
        delay = resp.headers.get("Retry-After", "")
        time.sleep(int(delay) if delay.isdigit() else 2**attempt)
    resp.raise_for_status()


def listing():
    url = "https://huggingface.co/api/models"
    params = {"filter": PARENT, "limit": 1000, "expand": FIELDS}
    folder = Path("catalog")
    folder.mkdir(exist_ok=True)
    with requests.Session() as session:
        i = 0
        while url:
            file = folder / f"page{i}.json"
            if file.exists():
                entries, url = json.loads(file.read_text())
            else:
                res = get(session, url, params=params)
                entries = res.json()
                url = res.links.get("next", {}).get("url")
                file.write_text(json.dumps([entries, url]))
            yield from entries
            params = None
            i += 1


def rank(kind, value):
    return hashlib.sha256(f"{SEED}/{kind}/{value}".encode()).hexdigest()


def eligible(entry):
    files = {s["rfilename"] for s in entry.get("siblings", [])}
    tags = entry.get("tags", [])
    return (
        not entry.get("gated", True)
        and entry.get("safetensors", {}).get("parameters") == {"BF16": 14768307200}
        and {"README.md", "config.json"} <= files
        and "adapter_config.json" not in files
        and any(re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f) for f in files)
        and entry.get("cardData", {}).get("base_model") in [BASE, [BASE]]
        and PARENT in tags
        and not EXCLUDED.search(entry["id"] + " " + " ".join(tags))
        and (
            {"llama-factory", "full"} <= set(tags)
            or any(FULL.fullmatch(t) for t in tags)
        )
    )


def main():
    pool = {entry["id"]: entry for entry in listing()}
    by_author = {}
    for item in pool.values():
        if eligible(item):
            by_author.setdefault(item["id"].split("/")[0].lower(), []).append(item)
    authors = sorted(by_author, key=lambda a: rank("owner", a))
    rows = []
    for i, author in enumerate(authors, 1):
        items = sorted(by_author[author], key=lambda x: rank("repo", x["id"]))
        for j, x in enumerate(items, 1):
            rows.append(
                {
                    "author_rank": i,
                    "repo_rank": j,
                    "repo": x["id"],
                    "revision": x["sha"],
                    "evidence": "|".join(
                        t
                        for t in x["tags"]
                        if t in ("llama-factory", "generated_from_trainer")
                        or "full" in t.lower()
                    ),
                    "downloads": x["downloads"],
                }
            )
    with open("frame.csv", "x", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        len(pool),
        "unique IDs,",
        len(rows),
        "eligible candidates,",
        len(authors),
        "publishers",
    )


if __name__ == "__main__":
    main()
