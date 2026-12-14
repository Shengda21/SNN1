#!/bin/bash
# E39 one-shot confirmatory evaluation (items B, C, E). Run ONCE, after prereg/e39_lock.md is written and the E39
# data are generated. Nothing is fitted on the E39 data: every weight, front-end matrix, variance estimate, k and
# crossing prediction is read from the locked files of the development stage.
# usage: cd "$(dirname "$0")" || exit 1 && setsid nohup bash e39_eval.sh > ../logs/e39_eval.log 2>&1 < /dev/null &
set -e
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
echo "LOCK_SHA256 ../prereg/e39_lock.md $(sha256sum ../prereg/e39_lock.md | cut -d' ' -f1) | CODE_SHA256 $(sha256sum e39_common.py e39_front.py e39_labelfree.py e39_spectral.py e39_judge.py e39_gen_data.py e39_eval.sh | awk '{printf "%s=%s ", $2, $1}')"
echo "LOCKED_ARTIFACTS $(cd ../results/sim && sha256sum e39_k.json e39_front_locked.npz e39_lf_locked.npz e39_spec_predictions.csv e36_locked.npz | awk '{printf "%s=%s ", $2, $1}')"
echo "DATA $(cd ../data_sim_e39 && sha256sum test_N.npz test_P1.npz e39_sim_traj_audit.json | awk '{printf "%s=%s ", $2, $1}')"
date "+START %Y-%m-%d %H:%M:%S %Z"
test ! -e ../results/sim/e39_front_units_e39.npz || { echo "E39 outputs exist: refusing to re-run"; exit 1; }
$PY -c "import json; a=json.load(open('../data_sim_e39/e39_sim_traj_audit.json')); assert not a['duplicates_param'] and not a['duplicates_path'] and not a['duplicates_within_new'], a; print('audit ok: min sup distance', a['min_sup_norm_distance_new_vs_previous_q'])"
$PY e39_front.py --stage e39 --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
$PY e39_front.py --stage summary --tag e39 --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
$PY e39_labelfree.py --stage e39 --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
$PY e39_labelfree.py --stage summary --tag e39 --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
$PY e39_spectral.py --stage e39 --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim
$PY e39_judge.py --res ../results/sim --tag e39
date "+END %Y-%m-%d %H:%M:%S %Z"
echo E39_EVAL_DONE
