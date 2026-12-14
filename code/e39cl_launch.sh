#!/bin/bash
# E39-A closed-loop runs (exploratory). At most 4 concurrent processes, nice 10, 1 CPU thread each.
#   bash e39cl_launch.sh pilot   -> seed-free references (ID-exact, oracle) + seed 0 of all learned candidates
#   bash e39cl_launch.sh full    -> seeds 1-4 of all learned candidates
#   bash e39cl_launch.sh holdout -> locked holdout (settings / seeds read from e39cl_holdout.env)
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
COMMON="--data_dir ../data_sim --xml_dir ../mujoco_menagerie/franka_emika_panda --runs ../runs25/sim --frozen ../runs25/sim/frozen.json --cfg e27_candidates.json"
DEV_SETTINGS="F0_c20,F0_c35,F0_c50,TF_c20,F15_c20,F15_c35,F15_c50,F25_c20,F25_c35,F25_c50"
NAMES="D-S:W-Q5 D-M:W-Q5 D-S+null:W-Q5 D-S|est:W-Q5 B-N"
mkdir -p ../results/sim/e39cl_parts ../logs
MODE=$1
TASKS=$(mktemp)
if [ "$MODE" = pilot ]; then
  OUTD=../results/sim/e39cl_parts; SET=$DEV_SETTINGS; EXTRA=""; TAG=dev
  echo "ref|-1|ID-exact,oracle" >> $TASKS
  for n in $NAMES; do echo "cand|0|$n" >> $TASKS; done
elif [ "$MODE" = full ]; then
  OUTD=../results/sim/e39cl_parts; SET=$DEV_SETTINGS; EXTRA=""; TAG=dev
  for s in 1 2 3 4; do for n in $NAMES; do echo "cand|$s|$n" >> $TASKS; done; done
elif [ "$MODE" = holdout ]; then
  source ./e39cl_holdout.env      # defines HO_SETTINGS, HO_REF_SEED, HO_NOISE_SEED
  OUTD=../results/sim/e39cl_holdout_parts; SET=$HO_SETTINGS; TAG=ho
  EXTRA="--ref_seed $HO_REF_SEED --noise_seed $HO_NOISE_SEED"
  mkdir -p $OUTD
  echo "ref|-1|ID-exact,oracle" >> $TASKS
  for s in 0 1 2 3 4; do for n in $NAMES; do echo "cand|$s|$n" >> $TASKS; done; done
else
  echo "usage: $0 pilot|full|holdout"; exit 1
fi
run_task() {
  IFS='|' read -r kind seed name <<< "$1"
  safe=$(echo "$name" | tr ':|+,' '____')
  out=$OUTD/e39cl_${TAG}_${safe}_s${seed}.csv
  log=../logs/e39cl_${TAG}_${safe}_s${seed}.log
  if [ "$kind" = ref ]; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY e39cl_closedloop.py $COMMON $EXTRA --settings $SET --oracles "$name" --out $out > $log 2>&1 < /dev/null
  else
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY e39cl_closedloop.py $COMMON $EXTRA --settings $SET --names "$name" --seeds $seed --out $out > $log 2>&1 < /dev/null
  fi
  echo "done $1 $(tail -1 $log)"
}
export -f run_task; export OUTD SET EXTRA TAG PY COMMON
cat $TASKS | xargs -d '\n' -P 4 -I{} bash -c 'run_task "{}"'
rm -f $TASKS
echo "E39CL_LAUNCH_DONE $MODE"
