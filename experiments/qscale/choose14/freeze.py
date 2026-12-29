"""Build the Qwen3-14B evidence manifest in a metadata-only staging directory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import requests
from catalog import BASE, get

FROZEN = "461aa4146d674efbe05332882d4aecc9baf722dc3d35f0a3f5abcf81cc2d5a35"
HUB = "https://huggingface.co"
EXPECTED = {
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 5120,
    "intermediate_size": 17408,
    "num_hidden_layers": 40,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "tie_word_embeddings": False,
}
# Audit of the 17 author winners, before any delta measurements.
DROP = {
    6: "The trainer gives a local parent path. No matching official revision stated.",
    7: "Explicit teacher/student transfer via a synthetic-digit corpus.",
    10: "The model card prose gives a different parent organization than its tags.",
    15: "Explicit distillation dataset.",
    17: "Possible distillation run (Mdist).",
}
EXTRA = {
    2: "qwen3_14B_dpo_full.yaml",
    9: "run_summary.json",
    11: "training_config.yaml",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(rows):
    """Read only static public metadata, never model code, weights or pickle files."""
    with requests.Session() as session:
        for row in rows:
            rank = int(row["author_rank"])
            repo, sha1 = row["repo"], row["revision"]
            meta = get(session, f"{HUB}/api/models/{repo}/revision/{sha1}").json()
            assert meta["sha"] == sha1
            assert meta["safetensors"]["parameters"] == {"BF16": 14768307200}
            names = {r["rfilename"] for r in meta["siblings"]}
            selected = {
                "README.md",
                "config.json",
                "trainer_state.json",
                "model.safetensors.index.json",
            }
            if rank in EXTRA:
                selected.add(EXTRA[rank])
            folder = Path("files", str(rank))
            folder.mkdir(parents=True, exist_ok=True)
            for file in sorted(selected & names):
                dest = folder / file
                content = get(session, f"{HUB}/{repo}/raw/{sha1}/{file}").content
                if file.endswith(".json"):
                    json.loads(content)
                if dest.exists() and dest.read_bytes() != content:
                    raise ValueError(("Metadata changed", repo, file))
                dest.write_bytes(content)


def make(row):
    rank = int(row["author_rank"])
    folder = Path("files", str(rank))
    cfg = json.loads((folder / "config.json").read_text())
    assert all(cfg[k] == v for k, v in EXPECTED.items())
    url = f"{HUB}/{row['repo']}/blob/{row['revision']}/"
    card = (folder / "README.md").read_text()
    assert "base_model: " + BASE in card
    tool = rank == 8
    proof = ["Direct Qwen/Qwen3-14B finetune declared in the model card and Hub tags."]
    if tool:
        assert "Full-parameter supervised fine-tuning" in card
        proof.append(
            "Model card specifies full-parameter BF16 SFT, 625 steps and FSDP2."
        )
    else:
        assert "- llama-factory" in card and "- full" in card
        assert "fine-tuned version of [Qwen/Qwen3-14B]" in card
        proof.append(
            "LLaMA-Factory training card includes full and generated_from_trainer tags."
        )
    if rank in (2, 11):
        config = (folder / EXTRA[rank]).read_text()
        assert (
            "finetuning_type: full" in config
            and "model_name_or_path: " + BASE in config
        )
        proof.append(
            "Published training configuration selects the same parent and full tuning."
        )
    if rank == 9:
        assert json.loads((folder / EXTRA[rank]).read_text())["base_model_name"] == BASE
        proof.append("Run summary also identifies the direct parent.")
    state = folder / "trainer_state.json"
    if state.exists():
        steps = json.loads(state.read_text())["global_step"]
        assert steps > 0
        proof.append(f"Trainer state reports {steps} optimizer steps.")
    index = folder / "model.safetensors.index.json"
    if index.exists():
        ix = json.loads(index.read_text())
        assert ix["metadata"]["total_size"] == 29536614400
        assert len(ix["weight_map"]) == 443
    model = {
        "repo": row["repo"],
        "revision": row["revision"],
        "base_model": BASE,
        "confidence": "training_config"
        if rank in (2, 11)
        else "explicit_card"
        if tool
        else "trainer_full_tag",
        "evidence": " ".join(proof),
        "source": url + EXTRA.get(rank, "README.md"),
        "card": url + "README.md",
        "author_rank": rank,
        "repo_rank": int(row["repo_rank"]),
        "layout": "sharded" if index.exists() else "single",
        "safetensors_bf16": 14768307200,
        "config_dtype": cfg.get("torch_dtype", cfg.get("dtype")),
        "metadata_sha256": {f.name: sha(f) for f in sorted(folder.iterdir())},
    }
    if tool:
        model["note"] = (
            "Config names float32. The Hub tensor metadata and training card identify BF16. Verify actual tensor dtypes before use."
        )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fetch", action="store_true", help="Download metadata for the frozen frame"
    )
    args = parser.parse_args()
    if sha(Path("frame.csv")) != FROZEN:
        raise ValueError("This review is specific to the published 14B frame.csv")
    with open("frame.csv", newline="") as src:
        rows = [r for r in csv.DictReader(src) if int(r["repo_rank"]) == 1]
    if args.fetch:
        fetch(rows)
    selected = [make(r) for r in rows if int(r["author_rank"]) not in DROP]
    assert len(selected) == 12
    for filename, prefix, group in [
        ("models", "s", selected[:10]),
        ("reserves", "r", selected[10:]),
    ]:
        items = [{"id": f"{prefix}{i:02d}", **m} for i, m in enumerate(group, 1)]
        Path(filename + ".json").write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    main()
