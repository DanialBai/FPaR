#!/bin/bash -l
set -euo pipefail
umask 077

root=${FUEL_RISK_ROOT:?Pass the CREATE project run directory}
cd "$root"
export PYTHONPATH="$root/code/vendor${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin=${FUEL_RISK_PYTHON:-python3}
case "$1" in
    income-prepare) exec "$python_bin" code/income_fit.py prepare --root "$root" ;;
    income-fit) exec "$python_bin" code/income_fit.py fit --root "$root" --part "$SLURM_ARRAY_TASK_ID" --parts "${2:-32}" ;;
    certificates) exec "$python_bin" code/stage_certificates.py --root "$root" --year "$SLURM_ARRAY_TASK_ID" ;;
    *) printf 'Unknown stage %s\n' "$1" >&2; exit 2 ;;
esac
