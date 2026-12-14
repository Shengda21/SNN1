#!/bin/bash
# E37 post-processing after all w37_* trainings finished (run on the training host):
#   E15 position / flip / stationarity for w37_*, moment dumps (w37_* + dm_* of the same seed), training diagnostics, analysis.
# usage: bash e37_post.sh [tag=w37]
TAG=${1:-w37}
PY=${PY:-python3}
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
set -x
for P in sim sarcos; do
  $PY e15_position.py --platform $P --runs ../runs/$P --members 'w37_*' --out ../results/$P --suffix _$TAG --no_traj_check
  $PY e15_flip.py --platform $P --runs ../runs/$P --members 'w37_*' --out ../results/$P --suffix _$TAG
  $PY e15_summary.py --platform $P --suffix _$TAG
  $PY e15_stationarity.py --platform $P --runs ../runs/$P --members 'w37_*' --out ../results/$P --suffix _$TAG
  $PY e15_summary.py --platform $P --suffix _$TAG
done
$PY e2x_dump_paired.py --platform sim --data_dir ../data_sim --runs ../runs/sim,../runs25/sim --out ../results/sim --mode orig \
   --conds N,O1:0.7,O1:1.0 --variants raw --roles cal,test --members "glob:w37_*,block:dm" --xblocks "" --seg 5 --tag $TAG --check
$PY e2x_dump_paired.py --platform sarcos --data_dir .. --runs ../runs/sarcos,../runs25/sarcos --out ../results/sarcos --mode orig \
   --conds N,O1:0.5,O1:0.7 --variants raw --roles cal,test --members "glob:w37_*,block:dm" --xblocks "" --tag $TAG --check
for P in sim sarcos; do
  $PY e37_report_train.py --platform $P
  $PY e37_analyze.py --platform $P --tag $TAG
done
echo E37_POST_DONE
