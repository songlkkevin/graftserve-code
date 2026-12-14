"""Count annual and sampled Chutes calls for a revision-pinned small-model inventory."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from chutes_family_overlap import BASE, GENERATION, HOUR_US, read_hour, tag_families


WINDOWS = [(0, 0), (22, 14_961_840_000_000), (44, 30_661_560_000_000)]
METADATA = ["model_name", "public_repo", "revision", "stored_parameters", "architecture",
            "weight_files_digest", "declared_base_models"]


def by_name(ids, names):
    counts = Counter()
    for endpoint, value in ids.items():
        if endpoint in names:
            counts[names[endpoint]] += value
    return counts


def run(inventory, catalog, monthly, shards, output):
    directory = Path(output)
    directory.mkdir(exist_ok=True, parents=True)
    manifest = pq.read_table(inventory, columns=METADATA)
    models = manifest["model_name"].to_pylist()
    if len(set(models)) != len(models):
        raise ValueError("Duplicate model name in inventory")
    names = {r["chute_id"]: r["name"] for r in pq.read_table(catalog, columns=["chute_id", "name"]).to_pylist()}
    annual_ids = Counter()
    for r in pq.read_table(monthly, columns=["chute_id", "model_requests"]).to_pylist():
        annual_ids[r["chute_id"]] += r["model_requests"]
    year = by_name(annual_ids, names)
    if set(models) - year.keys():
        raise ValueError("Inventory has models missing from the annual counts")
    manifest = manifest.append_column("year_api_calls", pa.array([year[n] for n in models], type=pa.int64()))

    # Prefer the reviewed common ancestor where documented. Otherwise accept a single
    # published parent, including when requests target that parent directly.
    families = {}
    checkpoints = {}
    members = defaultdict(set)
    for row in manifest.select(METADATA).to_pylist():
        name = row["model_name"]
        parents = row["declared_base_models"]
        base = BASE.get(name, parents[0] if len(parents) == 1 else name)
        key = row["weight_files_digest"]
        if not key:
            raise ValueError(f"Missing weight-file digest for {name}")
        families[name] = base
        checkpoints[name] = key
        members[base].add(key)
    families = {n: base for n, base in families.items() if len(members[base]) >= 2}
    winners = set()
    windows = []
    summary = {}
    for (shard_id, start), shard in zip(WINDOWS, shards, strict=True):
        sample = read_hour(shard, start)
        generations = pc.is_in(sample["function_name"], value_set=pa.array(sorted(GENERATION)))
        counts = by_name(Counter(sample["chute_id"].to_pylist()), names)
        gen = by_name(Counter(pc.filter(sample["chute_id"], generations).to_pylist()), names)
        tagged, active, stats = tag_families(sample, names, families, start + HOUR_US, checkpoints)
        windows.append(tagged.append_column("trace_shard", pa.repeat(pa.scalar(shard_id, type=pa.int8()), len(tagged))))
        winners.update(active)
        overlap = Counter(tagged.filter(tagged["overlaps_family_peer"])["model_name"].to_pylist())
        for field, values in [("api_calls", counts), ("generation_calls", gen), ("overlapping_calls", overlap)]:
            manifest = manifest.append_column(f"s{shard_id}_{field}", pa.array([values[n] for n in models], type=pa.int64()))
        summary[shard_id] = {"all_api_calls": len(sample), "small_names": len(counts.keys() & set(models)),
                             "small_generation_names": len(gen.keys() & set(models)), "families": stats}

    tagged = pa.concat_tables(windows)
    exported = tagged.filter(pc.is_in(tagged["model_name"], value_set=pa.array(sorted(winners), type=pa.string())))
    pq.write_table(exported, directory / "chutes_under20b_family_concurrency.parquet", compression="zstd")
    pq.write_table(manifest, directory / "chutes_under20b_models.parquet", compression="zstd")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", help="Published small-model Parquet with the pinned metadata columns")
    parser.add_argument("catalog", help="Chutes chute_models.parquet")
    parser.add_argument("monthly", help="Authors' monthly_requests_tokens_by_model.parquet")
    parser.add_argument("shards", nargs=3, metavar="SHARD", help="Chutes trace shards 0, 22 and 44 in that order")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.inventory, args.catalog, args.monthly, args.shards, args.output_dir), indent=2))
