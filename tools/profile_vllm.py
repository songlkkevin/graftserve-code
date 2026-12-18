#!/usr/bin/env python3
"""Profile a single NVIDIA GPU, vLLM V1 and dense BF16 text generation.

Default: separate PyTorch traces and kernel CSVs. With --capture, let an
external nsys/ncu process collect only the selected post-warmup phase.
"""
import argparse
import csv
import json
import os
import random
import statistics
import tempfile
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

PROJECTIONS = {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--model", help="Local HF model directory or Hub ID")
    weights.add_argument("--dummy-qwen3", action="store_true", help="Qwen3-8B shapes, offline random weights")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8, help="Decode steps after first token")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5, help="Unprofiled timing rounds")
    parser.add_argument("--eager", action="store_true", help="Disable graphs and label eager modules")
    parser.add_argument("--out", type=Path, default=os.getenv("GRAFTSERVE_RESULTS", "gpu-runs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture", choices=["prefill", "decode"], help="External CUDA profiler only")
    mode.add_argument("--time-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.prompt_len, args.steps, args.warmup, args.repeats) < 1:
        parser.error("batch, prompt-len, steps, warmup and repeats must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("gpu-memory-utilization must be in (0, 1]")
    return args


def dummy_model(folder):
    # Dimensions from https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json
    path = folder / "dummy-qwen3-8b"
    path.mkdir()
    config = dict(
        model_type="qwen3", architectures=["Qwen3ForCausalLM"], torch_dtype="bfloat16",
        num_hidden_layers=36, hidden_size=4096, intermediate_size=12288,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128,
        vocab_size=151936, max_position_embeddings=40960, rope_theta=1000000,
        rms_norm_eps=1e-6, tie_word_embeddings=False, attention_bias=False,
        use_sliding_window=False, bos_token_id=151643, eos_token_id=151645,
    )
    (path / "config.json").write_text(json.dumps(config, indent=2))
    print("Diagnostic only: random BF16 weights with Qwen3-8B dimensions", flush=True)
    return str(path)


def module_label(module):
    leaf = str(getattr(module, "prefix", "")).rsplit(".", 1)[-1]
    if leaf in PROJECTIONS:
        return leaf
    name = type(module).__name__
    if name in {"Attention", "RMSNorm", "RotaryEmbedding", "SiluAndMul", "LogitsProcessor"}:
        return name
    return None


@contextmanager
def annotate(torch, external):
    """Add short module ranges only to the diagnostic eager forward."""
    stack = []
    make_range = torch.cuda.nvtx.range if external else torch.profiler.record_function

    def enter(module, inputs):
        label = module_label(module)
        if label:
            marker = make_range("gs." + label)
            marker.__enter__()
            stack.append((module, marker))

    def leave(module, inputs, output):
        if stack and stack[-1][0] is module:
            stack.pop()[1].__exit__(None, None, None)

    hooks = torch.nn.modules.module
    before = hooks.register_module_forward_pre_hook(enter)
    after = hooks.register_module_forward_hook(leave)
    try:
        yield
    finally:
        before.remove()
        after.remove()
        while stack:
            stack.pop()[1].__exit__(None, None, None)


def aggregate(events):
    """Link GPU events to the emitting CPU thread via CUPTI correlation IDs."""
    ranges = defaultdict(list)
    for e in events:
        if e.get("cat") == "user_annotation" and e["name"].startswith("gs.") and "dur" in e:
            ranges[e["pid"], e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"][3:]))
    for items in ranges.values():
        items.sort()

    by_id = {}
    launches = defaultdict(list)
    for e in events:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver") or "dur" not in e:
            continue
        if e["name"].startswith(("cudaLaunch", "cuLaunch", "cudaGraphLaunch", "cuGraphLaunch")):
            launches[e["cat"], e["name"]].append(e["dur"])
        key = e.get("args", {}).get("correlation")
        items = ranges.get((e["pid"], e["tid"]))
        if items and key not in (None, 0, -1):
            i = bisect_right(items, (e["ts"], float("inf"))) - 1
            if i >= 0 and e["ts"] < items[i][1]:
                by_id[key] = items[i][2]

    kernels = defaultdict(list)
    for e in events:
        if e.get("cat") == "kernel" and "dur" in e:
            key = e.get("args", {}).get("correlation")
            kernels[by_id.get(key, "unassigned"), e["name"]].append(e["dur"])
    if not kernels:
        raise RuntimeError("No CUDA kernels in this trace. Check CUPTI and single-process vLLM, or use nsys.")
    return kernels, launches


def write_csv(path, groups, steps):
    total = sum(sum(times) for times in groups.values())
    ordered = sorted(groups.items(), key=lambda item: -sum(item[1]))
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["scope", "name", "calls", "total_us", "us_per_step", "mean_us", "median_us", "share_pct"])
        for (scope, name), times in ordered:
            us = sum(times)
            out.writerow([scope, name, len(times), round(us, 3), round(us / steps, 3),
                          round(us / len(times), 3), round(statistics.median(times), 3),
                          round(100 * us / total, 3) if total else 0])
    return ordered


def summarize(folder, phase, steps):
    events = json.loads((folder / f"{phase}.json").read_text())["traceEvents"]
    kernels, launches = aggregate(events)
    write_csv(folder / f"{phase}-launch.csv", launches, steps)
    top = write_csv(folder / f"{phase}-kernels.csv", kernels, steps)
    scopes = defaultdict(list)
    for (scope, _), times in kernels.items():
        scopes[scope, "all kernels"].extend(times)
    write_csv(folder / f"{phase}-scopes.csv", scopes, steps)
    print(f"\n{phase}  |  {steps} step(s)  |  top kernels by summed GPU time")
    total = sum(sum(times) for times in kernels.values())
    matched = sum(sum(times) for (scope, _), times in scopes.items() if scope in PROJECTIONS)
    if total and matched:
        print(f"Matched QKV/O/Gate-Up/Down: {matched/steps:.2f} us/step, "
              f"{100*matched/total:.1f}% of summed kernel time (check unassigned)")
    else:
        print("No projection attribution. Use eager plus the timeline for module names.")
    print("    calls    us/call    us/step  scope                 kernel (full names in CSV)")
    for (scope, name), times in top[:10]:
        print(f"{len(times):9d} {sum(times)/len(times):10.2f} {sum(times)/steps:10.2f}  {scope:20s}  {name[:100]}")


def run_batch(engine, prompts, sampling, args, phase_context):
    """One full prefill that samples token 1, followed by exactly D decodes."""
    for i, prompt in enumerate(prompts):
        engine.add_request(str(i), {"prompt_token_ids": list(prompt)}, sampling)
    for phase, steps in (("prefill", 1), ("decode", args.steps)):
        with phase_context(phase, steps):
            for i in range(steps):
                outputs = engine.step()
                expected = 1 if phase == "prefill" else i + 2
                if len(outputs) != args.batch or any(
                    len(o.outputs) != 1 or len(o.outputs[0].token_ids) != expected for o in outputs
                ):
                    raise RuntimeError(f"Unexpected {phase} step {i+1}, expected {args.batch} "
                                       f"sequences of {expected} generated tokens. Check KV capacity, "
                                       "scheduling and vLLM version. Discard this run.")
    if engine.has_unfinished_requests():
        raise RuntimeError("The batch did not finish after the expected step count.")


def main():
    args = options()
    # EngineCore must not run ahead in a separate process between profiler ranges.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    if args.dummy_qwen3:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise SystemExit("Use a CUDA-enabled PyTorch/vLLM environment on an NVIDIA GPU.")
    if args.model and Path(args.model).is_dir() and not (Path(args.model) / "config.json").is_file():
        raise SystemExit("Use a full HF model directory including config.json, or a Hub model ID.")
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = f"vllm-{'eager' if args.eager else 'auto'}-b{args.batch}-s{args.prompt_len}-"
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=args.out)).resolve()
    print(f"Results: {folder}", flush=True)
    output_len = 1 + args.steps
    max_len = args.prompt_len + output_len
    model = dummy_model(folder) if args.dummy_qwen3 else args.model
    engine_args = EngineArgs(
        model=model, load_format="dummy" if args.dummy_qwen3 else "auto",
        dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=args.gpu_memory_utilization,
        distributed_executor_backend="uni", async_scheduling=False, enforce_eager=args.eager,
        enable_prefix_caching=False, max_num_seqs=args.batch, max_model_len=max_len,
        max_num_batched_tokens=max(max_len, args.batch * args.prompt_len),
        skip_tokenizer_init=True, generation_config="vllm", disable_log_stats=True,
    )
    engine = LLMEngine.from_engine_args(engine_args)
    sampling = SamplingParams(temperature=0, ignore_eos=True, max_tokens=output_len, detokenize=False)
    rng = random.Random(42)
    prompts = [[rng.randrange(100, 10000) for _ in range(args.prompt_len)] for _ in range(args.batch)]
    metadata = dict(vars(args), gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                    cuda=torch.version.cuda, vllm=vllm.__version__, dtype="bfloat16",
                    compute_capability=torch.cuda.get_device_capability(),
                    max_num_batched_tokens=engine_args.max_num_batched_tokens,
                    async_scheduling=False, enable_prefix_caching=False, prompt_seed=42)
    (folder / "config.json").write_text(json.dumps(metadata, indent=2, default=str))

    def batch(context):
        run_batch(engine, prompts, sampling, args, context)

    for _ in range(args.warmup):
        batch(lambda phase, steps: nullcontext())
    torch.cuda.synchronize()
    if not args.capture:
        times = {"prefill": [], "decode": []}

        @contextmanager
        def measure(phase, steps):
            start = time.perf_counter()
            yield
            torch.cuda.synchronize()
            times[phase].append(1000 * (time.perf_counter() - start) / steps)

        for _ in range(args.repeats):
            batch(measure)
        (folder / "wall_ms_per_step.json").write_text(json.dumps(times, indent=2))
        for phase, samples in times.items():
            print(f"Unprofiled {phase}: {statistics.median(samples):.3f} ms/step "
                  f"(median of {len(samples)} batches, engine and host included)")
    if args.time_only:
        return

    @contextmanager
    def collect(phase, steps):
        if args.capture and phase != args.capture:
            yield
            return
        torch.cuda.synchronize()
        profiler = torch.cuda.profiler.profile() if args.capture else torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=args.eager,
        )
        with profiler:
            with annotate(torch, args.capture) if args.eager else nullcontext():
                yield
            torch.cuda.synchronize()
        if not args.capture:
            profiler.export_chrome_trace(str(folder / f"{phase}.json"))
            summarize(folder, phase, steps)

    batch(collect)
    print(f"Results: {folder}", flush=True)


if __name__ == "__main__":
    main()
