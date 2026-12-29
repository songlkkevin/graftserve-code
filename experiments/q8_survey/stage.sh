#!/usr/bin/env bash
# Prepare an isolated CPU workspace from the submodule and published manifest.
# The script builds tools only. It does not download checkpoints.
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: bash stage.sh FROZEN_RESULTS NEW_DIRECTORY" >&2; exit 2; fi
src=$(cd "$(dirname "$0")/../.." && pwd)
tables=$(realpath "$1")
mkdir "$2"
cd "$2"
q=experiments/q8_survey
p=experiments/pair_delta
mkdir -p "$q" "$p" kernels/codec compression metadata layout pair ulp prefix_extra xor
cp "$tables"/{frame.csv,models.json,pretrained.json} .
cp "$src"/"$q"/*.{py,sh,cpp,hpp} "$q"/
cp "$src"/"$p"/{c4plane.cpp,c4plane.hpp,grades.cpp,grades.py,grades.hpp,delta.py,pair_lut.hpp,pair_io.hpp,codec.cpp,coverage.cpp,format.hpp} "$p"/
cp "$src"/compression/{codec.cpp,t2.hpp} compression/
cp "$src"/kernels/codec/u8s.hpp kernels/codec/
cp "$q"/{fetch8.py,survey_io.py,reference.py,report.py,blocks.py,layers.py,merge.py,summarize.sh,replay.sh} .
cp "$q"/{ulp.py,ulp_batch.sh} ulp/
cp "$q"/{ulp.py,prefix_extra.py,prefix_batch.sh} prefix_extra/
cp "$q"/{xor_test.py,xor_scan.py} xor/
cp "$q"/pair_batch.sh pair/
for sub in experiments compression kernels; do ln -s "../$sub" pair/; done
python3 -B - <<'PY'
import json
from pathlib import Path
data=json.loads(Path('models.json').read_text())
Path('official.json').write_text(json.dumps(data['base']))
for i in range(1,11):
    rec=data[f's{i:02d}']
    assert int(rec['author_rank'])==i and int(rec['repo_rank'])==1
    Path(f'metadata/a{i:02d}_1.json').write_text(json.dumps(rec))
PY
build=(g++ -std=c++17 -fPIC -shared -O3 -march=native -Icompression)
"${build[@]}" -Ikernels "$p"/coverage.cpp "$q"/pair_raw.cpp -o pair/pair_native.so
"${build[@]}" -fopenmp "$q"/xor.cpp -o xor/xor.so
"${build[@]}" "$q"/reference.cpp -o reference.so
for i in 0 1 2; do
    "${build[@]}" -fopenmp "-DPREFIX_TRANSFORM=$i" "$q"/ulp.cpp -o "prefix_extra/prefix_$i.so"
done
cp prefix_extra/prefix_0.so ulp/libulp.so
export PYTHONPATH=.. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=''
(cd xor && python3 -B xor_test.py)
(cd ulp && python3 -B ulp.py --self-test)
(cd prefix_extra && python3 -B prefix_extra.py --self-test)
echo "Prepared $PWD"
