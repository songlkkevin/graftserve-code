"""Export verified same-base cohorts from an hour of the Chutes trace."""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


HOUR_US = 3_600_000_000
GENERATION = {"chat", "chat_stream", "completion", "completion_stream"}
# Names exactly as published in chute_models. Lineage sources are in docs/EXPERIMENTS.md.
BASE = {
    "deepseek-ai/DeepSeek-R1": "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-V3": "deepseek-ai/DeepSeek-V3-Base",
    "cognitivecomputations/Dolphin3.0-Mistral-24B": "mistralai/Mistral-Small-24B-Base-2501",
    "unsloth/Mistral-Small-24B-Instruct-2501": "mistralai/Mistral-Small-24B-Base-2501",
    "NousResearch/DeepHermes-3-Mistral-24B-Preview": "mistralai/Mistral-Small-24B-Base-2501",
    "microsoft/MAI-DS-R1-FP8": "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-V3.1": "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-V3.1-Terminus": "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-8B": "Qwen/Qwen3-8B-Base",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B": "meta-llama/Llama-3.3-70B-Instruct",
    "shisa-ai/shisa-v2-llama3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct": "Qwen/Qwen2.5-72B",
    "moonshotai/Kimi-Dev-72B": "Qwen/Qwen2.5-72B",
    "Qwen/Qwen3-14B": "Qwen/Qwen3-14B",
    "NousResearch/Hermes-4-14B": "Qwen/Qwen3-14B",
    "zai-org/GLM-4-32B-0414": "zai-org/GLM-4-32B-0414",
    "zai-org/GLM-Z1-32B-0414": "zai-org/GLM-4-32B-0414",
}


def concurrence(events):
    """Positive-length intervals with at least two distinct models in flight."""
    active = Counter()
    previous = 0
    windows = []
    duration_by_k = Counter()
    for time, changes in groupby(sorted(events), key=itemgetter(0)):
        if time > previous:
            duration_by_k[len(active)] += time - previous
            if len(active) >= 2:
                if windows and windows[-1][1] == previous:
                    windows[-1] = (windows[-1][0], time)
                else:
                    windows.append((previous, time))
        for _, model, delta in changes:
            active[model] += delta
            if active[model] == 0:
                del active[model]
        previous = time
    peak = max(duration_by_k, default=0)
    return windows, peak, duration_by_k[peak] if peak else 0


def read_hour(shard, window_start_us):
    # Each sampled hour fits inside the first row group of its time-ordered shard.
    source = pq.ParquetFile(shard)
    group = source.read_row_group(0)
    start = pc.cast(group["started_at"], pa.int64())
    window_end = window_start_us + HOUR_US
    if pc.min(start).as_py() > window_start_us or pc.max(start).as_py() < window_end:
        raise ValueError("The first row group must cover the requested hour")
    return group.filter(pc.and_(pc.greater_equal(start, window_start_us), pc.less(start, window_end)))


def tag_families(sample, names, base_map, window_end, checkpoint_keys=None):
    candidates = pa.array([key for key, name in names.items() if name in base_map], type=sample["chute_id"].type)
    selected = sample.filter(pc.is_in(sample["chute_id"], value_set=candidates))
    models = [names[key] for key in selected["chute_id"].to_pylist()]
    starts = pc.cast(selected["started_at"], pa.int64()).to_pylist()
    ends = pc.cast(selected["completed_at"], pa.int64()).to_pylist()

    events = defaultdict(list)
    intervals = []
    for model, s, e, fn, tokens in zip(
        models, starts, ends, selected["function_name"].to_pylist(), selected["ot"].to_pylist()
    ):
        if fn in GENERATION and tokens is not None and tokens > 0 and e is not None and e > s:
            e = min(e, window_end)
            key = checkpoint_keys[model] if checkpoint_keys is not None else model
            events[base_map[model]].extend([(s, key, 1), (e, key, -1)])
            intervals.append((s, e))
        else:
            intervals.append(None)

    summaries = {}
    windows_by_base = {}
    for base in sorted({base_map[m] for m in models}):
        windows, peak, peak_us = concurrence(events[base])
        windows_by_base[base] = ([s for s, _ in windows], [e for _, e in windows])
        summaries[base] = {"peak_K": peak, "peak_us": peak_us, "overlap_us": sum(e - s for s, e in windows)}

    flags = []
    winners = set()
    for model, interval in zip(models, intervals):
        if interval is None:
            flags.append(None)
            continue
        s, e = interval
        left, right = windows_by_base[base_map[model]]
        i = bisect_right(right, s)
        overlaps = i < len(left) and left[i] < e
        flags.append(overlaps)
        if overlaps:
            winners.add(model)

    tagged = selected.append_column("model_name", pa.array(models, type=pa.string()))
    tagged = tagged.append_column("base_model", pa.array([base_map[m] for m in models], type=pa.string()))
    tagged = tagged.append_column("overlaps_family_peer", pa.array(flags, type=pa.bool_()))
    return tagged, winners, summaries


def analyze(shard, catalog, output, window_start_us=0):
    sample = read_hour(shard, window_start_us)
    metadata = pq.read_table(catalog, columns=["chute_id", "name"]).to_pydict()
    names = dict(zip(metadata["chute_id"], metadata["name"]))
    counts = Counter(sample["chute_id"].to_pylist())
    tagged, winners, summaries = tag_families(sample, names, BASE, window_start_us + HOUR_US)
    models = tagged["model_name"].to_pylist()
    flags = tagged["overlaps_family_peer"].to_pylist()
    result = tagged.filter(pa.array([m in winners for m in models], type=pa.bool_()))
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(result, output, compression="zstd")

    model_counts = Counter(models)
    eligible = Counter(m for m, flag in zip(models, flags) if flag is not None)
    overlap = Counter(m for m, flag in zip(models, flags) if flag)
    return {
        "sample_rows": sample.num_rows,
        "observed_chute_ids": len(counts),
        "named_chute_ids": len(counts.keys() & names.keys()),
        "named_rows": sum(counts[k] for k in counts.keys() & names.keys()),
        "exported_rows": result.num_rows,
        "families": summaries,
        "models": {
            m: {"rows": model_counts[m], "eligible": eligible[m], "overlapping": overlap[m]}
            for m in sorted(winners)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="Time-ordered Chutes Parquet shard")
    parser.add_argument("catalog", type=Path, help="Original chute_models.parquet")
    parser.add_argument("output", type=Path, help="Filtered Parquet")
    parser.add_argument("--window-start-us", type=int, default=0, help="Hour start in trace-relative microseconds")
    args = parser.parse_args()
    print(json.dumps(analyze(args.shard, args.catalog, args.output, args.window_start_us), indent=2))
