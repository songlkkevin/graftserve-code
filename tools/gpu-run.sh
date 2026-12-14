#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ ${1:-} == --list ]]; then
    status=0
    for archive in gpu-runs/*.tar.gz; do
        [[ -f $archive ]] || { echo '请将结果包放入 gpu-runs/'; break; }
        printf '\n%s\n' "$archive"
        tar -xOzf "$archive" run.txt || status=1
    done
    exit "$status"
fi

if (( $# == 0 )) || [[ ! -f .gitmodules || ! -e graftserve-code/.git ]]; then
    echo '从父仓库运行 bash graftserve-code/tools/gpu-run.sh <命令> [参数...]' >&2
    exit 2
fi

mkdir -p gpu-runs
run=$(mktemp -d "$PWD/gpu-runs/graftserve-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
export GRAFTSERVE_RESULTS="$run/results"
mkdir "$GRAFTSERVE_RESULTS"

{
    printf 'start_utc=%s\n' "$(date -u +%FT%TZ)"
    for repo in . graftserve-code; do
        revision=$(git -C "$repo" rev-parse HEAD)
        changes=$(git -C "$repo" status --porcelain --ignore-submodules=all)
        printf '%s=%s%s\n' "${repo/#./parent}" "$revision" "${changes:+ (dirty)}"
    done
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv || echo 'GPU inventory unavailable'
    if command -v nvcc >/dev/null; then nvcc --version || true; fi
    printf 'command=%s\n' "$(printf ' %q' "$@")"
} > "$run/run.txt" 2>&1

set +e
"$@" 2>&1 | tee "$run/run.log"
codes=("${PIPESTATUS[@]}")
set -e
printf 'end_utc=%s\nexit_code=%s\ntee_exit_code=%s\n' "$(date -u +%FT%TZ)" "${codes[@]}" >> "$run/run.txt"

COPYFILE_DISABLE=1 tar -czf "$run.tar.gz.partial" -C "$run" run.txt run.log results
mv "$run.tar.gz.partial" "$run.tar.gz"
printf 'Download: %s.tar.gz\n' "$run"
if (( codes[0] != 0 )); then exit "${codes[0]}"; fi
exit "${codes[1]}"
