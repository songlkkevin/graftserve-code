#!/usr/bin/env bash
# From prefix_extra/ with survey_io.py one level up, after prefix_extra.py --self-test.
set -euo pipefail
export PYTHONPATH=.. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for id in s{01..10}; do
    until [[ -e ../ready/base.json && -e ../ready/$id.json ]]; do sleep 15; done
    echo "$(date -Is) starting $id"
    python3 -B prefix_extra.py --measure "$id"
    echo "$(date -Is) finished $id"
done
