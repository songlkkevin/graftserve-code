#!/usr/bin/env bash
# From graftserve-code/ with the Qwen3-8B weights mounted in the container.
set -euo pipefail
test -f /.dockerenv
dest=${1:?output directory}
card=${2:?physical GPU index}
layout=${3:-tiles}
[[ $card =~ ^[0-9]+$ ]]
dir=$(dirname "$0")
export PYTHONPATH="$PWD/kernels:$PWD/experiments/pair_delta:$PWD/experiments/qscale:$dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$dest"
bash "$dir/pair_tiles.sh" "$dest/build" "$layout"
sha256sum "$dir"/{bench_fragments.py,validate_fragments.sh} slices.json abc_slices.json \
    fullidx.json g109/build/native.so build/{pack,decode}.so >"$dest/build/host.sha"
smi() {
    nvidia-smi -i "$card" --query-gpu=index,uuid,name,memory.used,utilization.gpu \
        --format=csv,noheader,nounits
}
trial() (
    name=$1
    shift
    src="$dest/build"
    out="$dest/$name"
    mkdir "$out"
    cp "$src"/{sha256,host.sha,nvcc.version,flags.txt} "$out/"
    exec 7>.q8_h20.lock
    flock -s 7
    exec 8>".trial-$card.lock"
    flock -x 8
    sha256sum -c "$src/sha256" "$src/host.sha" >/dev/null
    smi >"$out/before.log"
    uuid=$(awk -F', *' '$3~/H20/ && $4+0<300 && $5+0<5{print $2}' "$out/before.log")
    if [[ $uuid != GPU-* ]]; then echo "No idle H20 on index $card" >&2; exit 1; fi
    CUDA_VISIBLE_DEVICES=$uuid python3 -Bu "$dir/bench_fragments.py" \
        --lib "$src/gpu.so" --layout "$layout" --output "$out/run" "$@" >"$out/run.log" 2>&1
    smi >"$out/after.log"
    echo "COMPLETE $name"
)
trial tune --models s02 s03 s07
trial sample --models s04 s05 s06 s08 s09 s10
trial full --full fullidx.json --span-only
