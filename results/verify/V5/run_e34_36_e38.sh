set -e
PY=${PY:-python3}
cd "$(dirname "$0")/../../../code" || exit 1
date
sha256sum e34_frontend.py e35_labelsplit.py e36_bandwidth.py e34_common.py e34_e38_adapter.py
$PY e34_frontend.py  --platform sarcos --data_dir .. --runs ../runs25/sarcos --res ../results/sarcos --stage newtest --noise_source e38 --tag e38
$PY e34_frontend.py  --platform sarcos --data_dir .. --runs ../runs25/sarcos --res ../results/sarcos --stage summary --tag e38
$PY e34_frontend.py  --platform sim --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --stage newtest --noise_source e38 --tag e38
$PY e34_frontend.py  --platform sim --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --stage summary --tag e38
$PY e35_labelsplit.py --platform sarcos --data_dir .. --runs ../runs25/sarcos --res ../results/sarcos --stage newtest --noise_source e38 --tag e38
$PY e35_labelsplit.py --platform sarcos --data_dir .. --runs ../runs25/sarcos --res ../results/sarcos --stage summary --tag e38
$PY e35_labelsplit.py --platform sim --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --stage newtest --noise_source e38 --tag e38
$PY e35_labelsplit.py --platform sim --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --stage summary --tag e38
$PY e36_bandwidth.py --stage test --data_dir ../data_sim --runs ../runs25/sim --res ../results/sim --noise_source e38 --tag e38
$PY e36_bandwidth.py --stage lockpair --data_dir ../data_sim --runs ../runs25/sim --frozen ../runs25/sim/frozen.json --res ../results/sim --noise_source e38 --tag e38
date
echo ALL_E38_DONE
