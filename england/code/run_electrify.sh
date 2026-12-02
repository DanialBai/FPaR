#!/bin/bash -l
#SBATCH --job-name=fpar-heat-pumps
#SBATCH --cpus-per-task=12
#SBATCH --mem=56G
#SBATCH --time=02:00:00
set -euo pipefail
umask 077

study_root=$(cd "${FUEL_RISK_ROOT:?Set FUEL_RISK_ROOT to the authorised England project}" && pwd)
code_dir="${FUEL_RISK_CODE:-${SLURM_SUBMIT_DIR:-$PWD}/england/code}"
python_bin="${FUEL_RISK_PYTHON:-python3}"
export PYTHONPATH="$code_dir:$study_root/code/python-packages:$study_root/code/vendor${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
seq 0 295 | xargs -P "${SLURM_CPUS_PER_TASK:-1}" -I '{}' "$python_bin" "$code_dir/electrify.py" lad --root "$study_root" --index '{}'
"$python_bin" "$code_dir/electrify.py" publish --root "$study_root"
