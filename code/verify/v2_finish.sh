#!/bin/bash
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=${PY:-python3}
TASK=$(dirname "$0")
"$PY" "$TASK/v2_recompute.py" e35_sarcos --device cuda
"$PY" "$TASK/v2_front_diagnostics.py"
"$PY" "$TASK/v2_recompute.py" e36 --device cuda
