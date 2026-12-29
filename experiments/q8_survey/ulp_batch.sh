#!/usr/bin/env bash
# Run from the working directory containing libulp.so, with survey_io.py one level up.
set -euo pipefail
export PYTHONPATH=.. OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for id in s{01..10}; do
    until [[ -e ../ready/base.json && -e ../ready/$id.json ]]; do sleep 15; done
    echo "$(date -Is) starting $id"
    python3 -B -c "import ulp; ulp.measure_all('$id')"
    echo "$(date -Is) finished $id"
done
