#!/usr/bin/env bash
# Run from a dedicated staging directory containing pair_native.so and experiments/.
# Parent contains survey_io.py and atomically published ready/<model>.json files.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=..
exec 9>pair_batch.lock
flock -n 9
deadline=$((SECONDS + 3 * 3600))
for model in s{01..10}; do
    if [[ -s "pair_${model}_summary.csv" && -s "pair_${model}.csv" ]]; then
        continue
    fi
    echo "$(date -Is) waiting for $model"
    until [[ -f ../ready/base.json && -f "../ready/$model.json" ]]; do
        if (( SECONDS >= deadline )); then
            echo "$(date -Is) timeout before $model" >&2
            exit 1
        fi
        sleep 15
    done
    echo "$(date -Is) starting $model"
    python3 -B experiments/q8_survey/pair.py "$model"
    echo "$(date -Is) verified $model"
done
for suffix in '' '_summary'; do
    file=pair${suffix:-_matrix}.csv
    python3 -B experiments/q8_survey/merge.py "$file" pair_s{01..10}${suffix}.csv
done
echo "$(date -Is) completed"
