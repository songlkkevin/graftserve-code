"""Freeze official file hashes, model cards, and available trainer evidence, with no model code."""

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sample import rank
from snap import get


def one(r):
    i = int(r["author_rank"])
    key = f"s{i:02d}"
    path = Path("metadata") / f"a{i:02d}_1.json"
    entry = json.loads(path.read_text())
    assert all(entry[k] == r[k] for k in r)
    repo, sha = entry["repo"], entry["revision"]
    card = path.with_suffix(".md").read_bytes()
    assert hashlib.sha256(card).hexdigest() == entry["card_sha256"]
    assert all(t in card for t in (b"Qwen/Qwen3-8B", b"- llama-factory", b"- full"))
    entry["card_url"] = f"https://huggingface.co/{repo}/blob/{sha}/README.md"
    for field in ("learning_rate", "num_epochs", "total_train_batch_size"):
        m = re.search(r"^- " + field + r":\s*([0-9eE.+-]+)", card.decode(), re.M)
        entry["reported_" + field] = float(m[1]) if m else None
    state = path.with_suffix(".state")
    if not state.exists():
        state.write_bytes(
            get(f"https://huggingface.co/{repo}/resolve/{sha}/trainer_state.json").content
        )
    entry["state_sha256"] = hashlib.sha256(state.read_bytes()).hexdigest()
    trainer = json.loads(state.read_bytes())
    entry["trainer_state"] = {
        k: trainer.get(k)
        for k in (
            "epoch",
            "global_step",
            "max_steps",
            "num_train_epochs",
            "train_batch_size",
            "total_flos",
        )
    }
    assert trainer["global_step"] > 0
    return key, entry


def manifest():
    rows = list(csv.DictReader(open("frame.csv")))
    owners = {}
    for row in rows:
        owners.setdefault(row["repo"].split("/")[0].lower(), []).append(row)
    people = sorted(owners, key=lambda s: rank("owner", s))
    for j, person in enumerate(people, 1):
        for k, r in enumerate(sorted(owners[person], key=lambda s: rank("repo", s["repo"])), 1):
            assert (int(r["author_rank"]), int(r["repo_rank"])) == (j, k)
    sample = [r for r in rows if int(r["author_rank"]) <= 10 and r["repo_rank"] == "1"]
    assert len(sample) == 10
    data = {"base": json.loads(Path("official.json").read_text())}
    with ThreadPoolExecutor(4) as pool:
        for i, record in pool.map(one, sample):
            data[i] = record
            print(
                i,
                record["repo"],
                record["reported_learning_rate"],
                record["trainer_state"]["global_step"],
                record["trainer_state"]["epoch"],
            )
    Path("models.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    manifest()
