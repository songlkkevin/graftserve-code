#!/usr/bin/env bash
# Single-GPU capture. Works from a GitHub ZIP or inside WorkBuddy /gpu-run.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
mode=${1:-}
case "$mode" in
    pilot|trace|time|nsys-prefill|nsys-decode|ncu-gate) ;;
    *) echo 'Usage: bash tools/h20.sh {pilot|trace|time|nsys-prefill|nsys-decode|ncu-gate} {--model PATH|--dummy-qwen3} [--batch B --prompt-len S --steps D]' >&2
       exit 2 ;;
esac

# The parent project's gpu-run.sh already tees output and archives results.
# Provide the same handoff for a standalone checkout, including on failure.
if [[ -z ${GRAFTSERVE_RESULTS:-} ]]; then
    mkdir -p gpu-runs
    run=$(mktemp -d "$PWD/gpu-runs/h20-$mode-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
    mkdir "$run/results"
    printf 'start_utc=%s\nmode=%s\n' "$(date -u +%FT%TZ)" "$mode" > "$run/run.txt"
    set +e
    GRAFTSERVE_RESULTS="$run/results" bash "$here/h20.sh" "$@" 2>&1 | tee "$run/run.log"
    codes=("${PIPESTATUS[@]}")
    set -e
    printf 'end_utc=%s\nexit_code=%s\ntee_exit_code=%s\n' "$(date -u +%FT%TZ)" "${codes[@]}" >> "$run/run.txt"
    tar -czf "$run.tar.gz.partial" -C "$run" run.txt run.log results
    mv "$run.tar.gz.partial" "$run.tar.gz"
    printf 'Download: %s.tar.gz\n' "$run"
    sha256sum "$run.tar.gz"
    if (( codes[0] != 0 )); then exit "${codes[0]}"; fi
    exit "${codes[1]}"
fi

shift
out=$GRAFTSERVE_RESULTS
mkdir -p "$out"
{
    echo "mode=$mode"
    if [[ -e "$here/../.git" ]]; then git -C "$here/.." rev-parse HEAD || true; fi
    (cd "$here" && sha256sum h20.sh profile_vllm.py)
    python3 --version
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv || true
    for tool in nsys ncu; do
        if command -v "$tool" >/dev/null; then "$tool" --version || true; else echo "$tool unavailable"; fi
    done
    python3 -c 'from importlib.metadata import distributions
for p in distributions():
    if p.name in ("torch", "vllm", "triton", "flashinfer-python", "flash-attn", "transformers"):
        print(p.name, p.version)'
} | tee "$out/environment.txt"

runner=(python3 "$here/profile_vllm.py")
case "$mode" in
    pilot) "${runner[@]}" --eager "$@" ;;
    trace) "${runner[@]}" "$@" ;;
    time)  "${runner[@]}" --time-only --warmup 5 --repeats 20 --steps 32 "$@" ;;
    nsys-*)
        phase=${mode#nsys-}
        nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,cublas \
            --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
            -o "$out/$phase" "${runner[@]}" --capture "$phase" "$@"
        rep="$out/$phase.nsys-rep"
        for report in cuda_gpu_kern_sum cuda_api_sum cuda_kern_exec_sum nvtx_kern_sum; do
            if ! nsys stats --report "$report" --format csv --output - "$rep" > "$out/$phase-$report.csv"; then
                echo "nsys stats: $report unavailable, inspect the .nsys-rep" >&2
            fi
        done
        ;;
    ncu-gate)
        ncu --profile-from-start off --nvtx --nvtx-include 'gs.gate_up_proj/' \
            --launch-count 1 --section SpeedOfLight --section MemoryWorkloadAnalysis \
            --section LaunchStats --section Occupancy -o "$out/gate-up" \
            "${runner[@]}" --capture decode --eager "$@"
        ;;
esac
