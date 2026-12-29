# Qwen3-14B author-level sample

The December 25, 2026 Hub listing returned 411 unique public model IDs with the
direct Qwen/Qwen3-14B finetune relationship. The frozen frame in
`results/qscale/14/frame.csv` contains the 35 repositories from 17 publishers
that met the metadata filters. Each had the official BF16 parameter count, an
explicit full-tuning tag and a direct parent declaration. See `eligible` in
`catalog.py` for the exact filters. This favors explicit documentation and
LLaMA-Factory training cards.

Authors and repositories within each author were separately ordered by SHA-256
of `20261225/owner/<lowercase publisher>` and `20261225/repo/<repository id>`.
Only the first repository per publisher was inspected. Five publishers were
excluded for ambiguous parentage or indications of distillation. See `DROP` in
`freeze.py` for each reason. The first ten remaining authors form the sample
and the next two are reserves. Selection used training metadata before any
measurements of weight differences.

Two samples have published training configurations specifying full tuning.
Seven have generated full-training tags and trainer state. One has an explicit
full-training statement in its model card. Evidence levels describe the
published record and cannot establish which parameters received gradients.
The single-file s06 configuration names float32. Its sampled safetensors
headers confirmed BF16 for all 21 projections.

## Replay

Run these scripts from an empty staging directory with Python 3 and requests.
Set `scripts` to this directory and `results` to the project's
`results/qscale/14` directory, both as absolute paths.

```sh
cp "$results/frame.csv" .
python3 "$scripts/freeze.py" --fetch
cmp models.json "$results/models.json"
cmp reserves.json "$results/reserves.json"
```

Only public static metadata is fetched. Omit `--fetch` to reuse the cached
`files/` directory. In a separate empty directory, run
`python3 "$scripts/catalog.py"` to create a fresh frame from the live Hub.
Repository availability, downloads, revisions and rankings can change.
The manual review in `freeze.py` is tied to the checksum of the original frame.
