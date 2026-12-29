#!/usr/bin/env bash
# Run from the survey workspace. IDs are optional for a partial sanity check.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES='' PYTHONPATH=..
out=${OUT:-out}
mkdir -p "$out"
dest=$(realpath "$out")
ids=("$@")
if [[ $# == 0 ]]; then ids=(s{01..10}); fi
cp frame.csv models.json pretrained.json "$dest"
(
  cd ulp
  python3 -B ulp.py --summarize "${ids[@]}" --dest "$dest"
)
(
  cd prefix_extra
  python3 -B prefix_extra.py --summarize "${ids[@]}" --dest "$dest"
)
merge() {
  local kind="$1" target="$2" id
  local files=()
  for id in "${ids[@]}"; do
    case "$kind" in
      pair_matrix) files+=("pair/pair_$id.csv");;
      pair_summary) files+=("pair/pair_${id}_summary.csv");;
      xor_*) files+=("xor/$id/$kind.csv");;
    esac
  done
  python3 -B merge.py "$target" "${files[@]}"
}
for k in pair_matrix pair_summary xor_matrix xor_summary xor_hist xor_tiles; do
  merge "$k" "$dest/$k.csv"
done
python3 -B report.py --collect . --path "$dest" "${ids[@]}"
python3 -B blocks.py --collect . --path "$dest" "${ids[@]}"
