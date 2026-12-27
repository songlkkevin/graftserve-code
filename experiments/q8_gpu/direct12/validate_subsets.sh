#!/usr/bin/env bash
# Run from the checkout in the H20 container. Share the lock with single-pair runs.
set -euo pipefail
test -f /.dockerenv
dest=${1:?output directory}
card=${2:?physical GPU index}
phase=${3:-all}
[[ $card =~ ^[0-9]+$ ]]
D=$(dirname "$0")
M="$D/../multi"
export PYTHONPATH="$PWD/kernels:$PWD/experiments/pair_delta:$PWD/experiments/qscale:$PWD/$D:$PWD/$M"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
build="$dest/build"
variant=${4:-subsets}
case "$variant" in
    subsets)
        plan_args=()
        bench_args=(--direct12)
        probe=probe_subsets.py
        probe_args=()
        checks=160
        single=(01 02 03 04)
        pilot=(01 012 0123 01234 12 123 1234)
        extra=(g109/build/native.so)
        ;;
    mapped-c)
        plan_args=(--mapped-c)
        bench_args=(--mapped-c "$build/mapped.so")
        probe=probe_mapped.py
        probe_args=("${bench_args[@]}")
        checks=768
        single=()
        pilot=(012 0123 01234 12 123 1234)
        extra=("$D"/{probe_mapped.py,probe_words.py,report_checks.py} "$M/probe_multi.py")
        ;;
    *) echo "Expected subsets or mapped-c" >&2; exit 2 ;;
esac

case "$phase" in
    build|pilot|all)
        mkdir "$dest"
        bash "$D/pair_tiles.sh" "$build" "$variant"
        printf '%s\n' "$variant" >"$build/variant"
        if [[ $variant == mapped-c ]] && grep -q '^-DGS_MAPPED_EXTRA=' "$build/flags.txt"; then
            extra+=("$D/probe_repairs.py")
        fi
        sha256sum "$M"/{bank_multi.py,bench_multi.py} "$D"/{validate_subsets.sh,check_subsets.py,subset_plan.py} \
            slices.json abc_slices.json cd12manifest.json "$build/variant" "${extra[@]}" build/{pack,decode}.so \
            experiments/q8_gpu/c/codec.so >"$build/host.sha"
        CUDA_VISIBLE_DEVICES="" python3 -B "$D/check_subsets.py" "$build/gpu.so" "${plan_args[@]}"
        echo COMPILED
        ;;
    run|ordinary|pressure|holdout|safe|smoke) test -f "$build/host.sha" ;;
    *) echo "Expected all, build, smoke, pilot, run, ordinary, pressure, holdout, or safe" >&2; exit 2 ;;
esac

if [[ -f "$build/variant" ]]; then
    test "$(cat "$build/variant")" = "$variant"
elif [[ $variant != subsets ]]; then
    echo "Missing mapped-c build metadata" >&2
    exit 1
fi

smi() {
    nvidia-smi -i "$card" --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits
}

trial() (
    name=$1
    shift
    dir="$dest/$name"
    mkdir "$dir"
    cp "$build"/{sha256,host.sha,nvcc.version,flags.txt} "$dir/"
    exec 7>.q8_h20.lock
    flock -s 7
    exec 8>".trial-$card.lock"
    flock -x 8
    sha256sum -c "$build/sha256" "$build/host.sha" >/dev/null
    smi >"$dir/before.log"
    uuid=$(awk -F', *' '$3~/H20/ && $4+0<300 && $5+0<5{print $2}' "$dir/before.log")
    if [[ $uuid != GPU-* ]]; then echo "No idle H20 on index $card" >&2; exit 1; fi
    export CUDA_VISIBLE_DEVICES=$uuid
    if [[ $name == safe ]]; then
        unset LD_PRELOAD
        export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
        if [[ $variant == mapped-c ]]; then
            if grep -q '^-DGS_MAPPED_EXTRA=' "$build/flags.txt"; then
                probe=probe_repairs.py
                extra=("$D/$probe" "$D/probe_mapped.py" "$D/probe_words.py" "$D/report_checks.py" "$M/probe_multi.py")
            fi
            sha256sum "${extra[@]}" >"$dir/probes.sha"
        fi
        for tool in memcheck synccheck; do
            compute-sanitizer --tool "$tool" --error-exitcode 77 python3 -Bu "$D/$probe" "${probe_args[@]}" \
                --lib "$build/gpu.so" >"$dir/$tool.log" 2>&1
            tail -3 "$dir/$tool.log"
            test "$(grep -c '^CHECK' "$dir/$tool.log")" = "$checks"
        done
    else
        python3 -Bu "$M/bench_multi.py" "${bench_args[@]}" --lib "$build/gpu.so" --tags 0 \
            --output "$dir/$name.jsonl" "$@" >"$dir/$name.log" 2>&1
    fi
    smi >"$dir/after.log"
    echo COMPLETE "$name"
)
ordinary=(s02 s04 s06 s07)
if [[ $phase == pilot || $phase == smoke ]]; then
    trial pilot --models "${ordinary[@]}" --cases "${pilot[@]}" \
        --seeds 40217 --samples 41 --warmup 10 --rows 1 8 1,8 8,1
fi
if [[ $phase == all || $phase == run || $phase == ordinary ]]; then
    trial ordinary --models "${ordinary[@]}" --cases all "${single[@]}" --check-permutations
fi
if [[ $phase == all || $phase == run || $phase == pressure ]]; then
    trial pressure --models s02 s03 s07 s09 --cases all "${single[@]}" --check-permutations --span-only
fi
if [[ $phase == all || $phase == run || $phase == holdout ]]; then
    trial holdout --models s04 s05 s08 s10 --cases all "${single[@]}" --check-permutations --span-only
fi
if [[ $phase == all || $phase == safe ]]; then
    trial safe
fi
echo DONE "$phase"
