#!/usr/bin/env bash
# Run inside graftserve-code with a survey directory containing ready/ and work/.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
q=experiments/q8_survey
p=experiments/pair_delta
c++ -std=c++17 -O3 -march=native -fPIC -shared -Icompression -I"$p" \
    "$p"/c4plane.cpp "$p"/grades.cpp compression/codec.cpp "$q"/details.cpp "$q"/split.cpp -o layouts.so
python3 -Bu "$q"/evaluate.py "$@"
