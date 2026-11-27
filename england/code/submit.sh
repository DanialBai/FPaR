#!/bin/bash -l
# Run on a CREATE login/transfer host. Each input path is on shared project storage.
set -euo pipefail
umask 077
root=${FUEL_RISK_ROOT:?Set the absolute CREATE project path}
python_bin=${FUEL_RISK_PYTHON:?Select the project-compatible Python interpreter}
cd "$root"
export FUEL_RISK_ROOT FUEL_RISK_PYTHON
export PYTHONPATH="$root/code/python-packages:$root/code/vendor${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
test -s raw/domestic-csv.zip.sha256
test -s raw/context/published-six-lsoa.csv
test -s raw/context/scenario_registry.csv
test -s raw/context/construction_age_registry.csv
mkdir -p logs intermediate results
if [[ -f results/england-20260630/manifest.json ]]; then
    echo "Aggregate manifest already present at $root/results/england-20260630"
    exit 0
fi
exec 9>logs/submit.lock
flock -n 9 || { echo "Submission in progress" >&2; exit 1; }
if [[ -s logs/production-jobs.tsv ]]; then
    ids=$(awk 'NF == 2 {print $2}' logs/production-jobs.tsv | paste -sd, -)
    if [[ -n "$ids" ]] && [[ -n "$(squeue --noheader --jobs="$ids" --format='%i' 2>/dev/null)" ]]; then
        cat logs/production-jobs.tsv
        exit 0
    fi
fi
submit() {
    local name="$1" id
    shift
    id=$(sbatch --parsable --account=kcl --partition=cpu --job-name="eng-$name" \
        --output="$root/logs/$name-%A-%a.log" "$@")
    printf '%s\t%s\n' "$name" "$id" >> "$receipt"
    printf '%s\n' "$id"
}
receipt=$(mktemp "$root/logs/submission.XXXXXXXX")
"$python_bin" code/public_inputs.py --root "$root"
"$python_bin" code/maps.py --root "$root"
src=$(submit income-src --cpus-per-task=1 --mem=3G --time=00:20:00 code/create_job.sh income-prepare)
fit=$(submit income --dependency=afterok:"$src" --array=0-31%14 --mem=3G --time=01:00:00 code/create_job.sh income-fit 32)
year=$(submit epc --array=2008-2026%8 --mem=10G --time=01:00:00 code/create_job.sh certificates)
geo=$(submit geography --mem=8G --time=00:40:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/geography.py" --root "$FUEL_RISK_ROOT"')
cal=$(submit calibrate --dependency=afterok:"$fit":"$geo" --mem=5G --time=00:30:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/calibrate.py" --root "$FUEL_RISK_ROOT"')
pilot=$(submit six-pilot --dependency=afterok:"$year":"$geo" --mem=6G --time=00:30:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/housing.py" --root "$FUEL_RISK_ROOT" --lad E06000023')
homes=$(submit housing --dependency=afterok:"$pilot" --array=0-295%28 --mem=4G --time=00:25:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/housing.py" --root "$FUEL_RISK_ROOT" --index "$SLURM_ARRAY_TASK_ID"')
risk=$(submit risk --dependency=aftercorr:"$homes",afterok:"$cal" --array=0-295%24 --mem=2G --time=00:18:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/risk.py" --root "$FUEL_RISK_ROOT" --index "$SLURM_ARRAY_TASK_ID"')
submit publish --dependency=afterok:"$risk" --mem=4G --time=00:20:00 --wrap='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/publish.py" --root "$FUEL_RISK_ROOT"' > /dev/null
cp "$receipt" logs/production-jobs.tsv
cat "$receipt"
