#!/usr/bin/env bash
# From the graftserve-code checkout, before making a GPU visible to the runner.
set -euo pipefail
out=$1
extra=()
inputs=()
case ${2:-tiles} in
    tiles) source=pair_tiles.cu ;;
    words|mixed14) source=pair_words.cu ;;
    cyclic) source=pair_words.cu; extra=(-DGS_CYCLIC_WORDS) ;;
    subsets) source=subsets.cu
        inputs=("$(dirname "$0")"/pair_words.cu "$(dirname "$0")"/../multi/{bank_multi.py,bench_multi.py}) ;;
    group-c) source=group_c.cu
        inputs=("$(dirname "$0")"/{pair_words.cu,subsets.cu} "$(dirname "$0")"/../multi/{bank_multi.py,bench_multi.py}) ;;
    mapped-c) source=group_c.cu; extra=(-DGS_MAPPED_C)
        inputs=("$(dirname "$0")"/{pair_words.cu,subsets.cu,mapped_packet.cuh,mapped_fast.cuh,flat.cuh,mapped.cpp,mapped_banks.hpp,mapped.py,mapped_format.py,flat_base.hpp,flat.py} "$(dirname "$0")"/../multi/{bank_multi.py,bench_multi.py}) ;;
    compact) source=pair_words.cu; extra=(-DGS_CYCLIC_WORDS -DGS_COMPACT_WORDS)
        inputs=("$(dirname "$0")"/{compact.cuh,flat.cuh,flat.cpp,flat_base.hpp,flat.py}) ;;
    *) echo "Expected tiles, words, cyclic, compact, group-c, mapped-c, subsets or mixed14" >&2; exit 2 ;;
esac
dir=$(dirname "$0")
multi="$dir/../multi"
mkdir "$out"
export CUDA_VISIBLE_DEVICES=""
nvcc --version >"$out/nvcc.version"
flags=(-std=c++17 -O3 -Iexperiments/pair_delta -Ikernels -arch=sm_90 --expt-relaxed-constexpr
       -lineinfo -Xcompiler=-fPIC,-fno-gnu-unique -Xptxas=-v --threads=4 -shared "${extra[@]}")
printf '%s\n' "${flags[@]}" >"$out/flags.txt"
nvcc "${flags[@]}" "$dir/$source" -o "$out/gpu.so" >"$out/nvcc.log" 2>&1
if [[ ${2:-tiles} == compact ]]; then
    "${CXX:-c++}" -std=c++17 -O3 -Iexperiments/pair_delta -fPIC -shared "$dir/flat.cpp" -o "$out/flat.so"
    inputs+=("$out/flat.so")
elif [[ ${2:-tiles} == mapped-c ]]; then
    opts=()
    if [[ -n ${GS_MAPPED_EXTRA:-} ]]; then
        [[ $GS_MAPPED_EXTRA =~ ^(0|[1-9][0-9]{0,2})$ ]] && (( GS_MAPPED_EXTRA <= 160 )) || {
            echo "GS_MAPPED_EXTRA must be an integer between 0 and 160" >&2
            exit 2
        }
        opts+=("-DGS_MAPPED_EXTRA=$GS_MAPPED_EXTRA")
    fi
    case ${GS_MAPPED_BALANCED:-0} in
        0) ;;
        1) opts+=(-DGS_MAPPED_BALANCED) ;;
        *) echo "GS_MAPPED_BALANCED must be 0 or 1" >&2; exit 2 ;;
    esac
    if (( ${#opts[@]} )); then
        printf '%s\n' "${opts[@]}" >>"$out/flags.txt"
    fi
    "${CXX:-c++}" -std=c++17 -O3 -Iexperiments/pair_delta -fPIC -shared "${opts[@]}" "$dir/mapped.cpp" -o "$out/mapped.so"
    inputs+=("$out/mapped.so")
fi
sha256sum "${inputs[@]}" "$dir/$source" "$dir"/{pair_tiles.sh,bench_fragments.py,directory.py,fragments.py,words.py} \
    "$multi"/{multi.cu,packet.cuh,bounded.cuh,u8.cuh} \
    experiments/pair_delta/{format.hpp,packet.cuh,joint.cuh,delta.py,device.py} \
    experiments/qscale/{measure.py,gpu/c_packet.cuh} \
    kernels/common/{problem,stream,stripe,operand}.cuh \
    kernels/codec/{direct12,u8s}.cuh kernels/decode/inputs.cuh \
    "$out"/{gpu.so,nvcc.version,flags.txt} >"$out/sha256"
awk '/Compiling entry/{n++} /[1-9][0-9]* bytes spill/{s++} END{print "kernels",n,"spilling",s+0}' "$out/nvcc.log"
