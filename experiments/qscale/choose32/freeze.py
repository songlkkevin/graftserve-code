"""Recheck rank and metadata, then prefer positive trainer steps within each owner."""

import csv
import hashlib
import json
import re
from pathlib import Path

from inspect32 import cache, folder, one
from sample import BASE, rank

official = "9216db5781bf21249d130ec9da846c4624c16137"


def record(owner, within):
    stem = f"a{owner:02d}_{within}"
    meta = folder / f"{stem}.json"
    row = rows[owner, within]
    if not meta.exists():
        one(row)
    m = json.loads(meta.read_text())
    assert all(m[k] == v for k, v in row.items())
    card = meta.with_suffix(".md").read_text()
    assert m["card_sha256"] == hashlib.sha256(card.encode()).hexdigest()
    assert not re.search(
        r"(?i)\b(?:[q]?lora|adapter|peft|quantized|merged|distillation|distilled|pretraining)\b|Qwen3-32B-Base",
        card,
    )
    assert re.search(
        r"fine-tuned version of \[Qwen/Qwen3-32B\]|trained from `Qwen/Qwen3-32B`", card
    )
    assert m["evidence"].split("|")[:2] == ["llama-factory", "full"]
    steps = m["trainer_state"]["global_step"]
    m["confidence"] = (
        "full_tag_and_trainer_steps" if steps else "publisher_full_tag_only"
    )
    m["base_model"] = BASE
    m["base_revision"] = official
    m["author_rank"] = owner
    m["repo_rank"] = within
    m["downloads"] = int(m["downloads"])
    if steps:
        assert steps > 0
        m["trainer_source"] = m["source"].replace("README.md", "trainer_state.json")
    if (owner, within) == (3, 1):
        cfg = "training_configs/g1_diverse_tezos_100k_32b__Qwen3-8B_train_config.yaml"
        src = m["source"].replace("README.md", cfg)
        doc = cache(folder / "a03_1.yaml", src.replace("/blob/", "/raw/")).decode()
        assert "finetuning_type: full" in doc and "stage: sft" in doc
        assert ("models--Qwen--Qwen3-32B/snapshots/" + official) in doc
        m["training_config_source"] = src
        m["training_config_sha256"] = hashlib.sha256(doc.encode()).hexdigest()
        m["confidence"] = "full_config_and_trainer_steps"
    return m


def supplemental():
    """A separately identified, prose-only reserve outside the original tag frame."""
    m = one(
        {
            "author_rank": None,
            "repo_rank": None,
            "repo": "SungJoo/cradle-dialogue-qwen3-32b-2epoch",
            "revision": "37a9ac51cfca3255fac85a1edbf937f49d73d7fa",
            "evidence": "Full fine-tune (no LoRA)",
            "downloads": 30,
        }
    )
    assert m["trainer_state"]["global_step"] == 3208
    m["confidence"] = "full_statement_and_trainer_steps"
    m["base_model"] = BASE
    m["base_revision"] = official
    m["trainer_source"] = m["source"].replace("README.md", "trainer_state.json")
    m["outside_frame"] = True
    m["id"] = "alt03"
    return m


if __name__ == "__main__":
    with open("frame.csv") as f:
        rows = {
            (int(r["author_rank"]), int(r["repo_rank"])): r for r in csv.DictReader(f)
        }
    owners = {}
    for r in rows.values():
        owners.setdefault(r["repo"].split("/")[0].lower(), []).append(r["repo"])
    for i, owner in enumerate(sorted(owners, key=lambda x: rank("owner", x)), 1):
        for j, repo in enumerate(
            sorted(owners[owner], key=lambda x: rank("repo", x)), 1
        ):
            assert rows[i, j]["repo"] == repo
    main = [
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 2),
        (6, 1),
        (9, 1),
        (10, 1),
        (11, 1),
        (8, 1),
    ]
    backups = [(5, 4), (11, 2)]
    for entries, name, prefix in [
        (main, "models", "s"),
        (backups, "alternates", "alt"),
    ]:
        out = []
        for idx, (o, j) in enumerate(entries, 1):
            r = record(o, j)
            r["id"] = f"{prefix}{idx:02}"
            if idx <= 9:
                assert r["trainer_state"]["global_step"] > 0
            out.append(r)
            print(r["id"], r["repo"], r["revision"], r["confidence"])
        if name == "alternates":
            out.append(supplemental())
        Path(name + ".json").write_text(json.dumps(out, indent=2) + "\n")
