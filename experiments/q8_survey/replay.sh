#!/usr/bin/env bash
# Run in an isolated directory prepared by stage.sh. Downloads ~164 GB.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' Q8_SURVEY="$PWD"
ids=(s{01..10})
python3 -Bu fetch8.py "${ids[@]}"
python3 -Bu reference.py > reference.log
bash experiments/q8_survey/layout.sh "${ids[@]}" > layout.log
(cd pair && bash pair_batch.sh > pair_batch.log)
(cd ulp && bash ulp_batch.sh > ulp_batch.log)
(cd prefix_extra && bash prefix_batch.sh > prefix_batch.log)
(cd xor && PYTHONPATH=.. OMP_NUM_THREADS=8 python3 -B xor_scan.py "${ids[@]}" > batch.log)
bash summarize.sh
python3 -B layers.py
