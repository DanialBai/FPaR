#!/bin/bash -l
# Run on a CREATE login host after the primary England run has published its manifest.
# Adds the mechanism, response and price-surface aggregates without touching the primary outputs.
set -euo pipefail
umask 077
root=${FUEL_RISK_ROOT:?Set the absolute CREATE project path}
python_bin=${FUEL_RISK_PYTHON:?Select the project-compatible Python interpreter}
cd "$root"
export FUEL_RISK_ROOT FUEL_RISK_PYTHON
export PYTHONPATH="$root/code:$root/code/python-packages:$root/code/vendor${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
test -s results/england-20260630/manifest.json
test -s code/extension.py
mkdir -p logs intermediate/extension-v2
if [[ -f results/england-20260630-extension-v2/manifest.json ]]; then
    echo "Extension manifest already present at $root/results/england-20260630-extension-v2"
    exit 0
fi
exec 9>logs/submit-extension.lock
flock -n 9 || { echo "Submission in progress" >&2; exit 1; }
if [[ -s logs/extension-jobs.tsv ]]; then
    ids=$(awk 'NF == 2 {print $2}' logs/extension-jobs.tsv | paste -sd, -)
    if [[ -n "$ids" ]] && [[ -n "$(squeue --noheader --jobs="$ids" --format='%i' 2>/dev/null)" ]]; then
        cat logs/extension-jobs.tsv
        exit 0
    fi
fi
partition=cpu
if [[ "${1:-}" == "--parallel" ]]; then
    partition=interactive_cpu
fi
submit() {
    local name="$1" id
    shift
    id=$(sbatch --parsable --account=kcl --partition="$partition" --job-name="ext-$name" \
        --export=ALL --output="$root/logs/ext-$name-%A-%a.log" "$@")
    printf '%s\t%s\n' "$name" "$id" >> "$receipt"
    printf '%s\n' "$id"
}
receipt=$(mktemp "$root/logs/extension-submission.XXXXXXXX")
run='"$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/extension.py"'
ref=$(submit reference --cpus-per-task=1 --mem=16G --time=01:30:00 --wrap="$run reference --root \"\$FUEL_RISK_ROOT\"")
if [[ "$partition" == interactive_cpu ]]; then
    workers='seq 0 295 | xargs -P 12 -I{} "$FUEL_RISK_PYTHON" "$FUEL_RISK_ROOT/code/extension.py" lad --root "$FUEL_RISK_ROOT" --index {}'
    lad=$(submit lad --dependency=afterok:"$ref" --cpus-per-task=12 --mem=56G --time=04:00:00 --wrap="$workers")
else
    lad=$(submit lad --dependency=afterok:"$ref" --array=0-295%40 --cpus-per-task=1 --mem=8G --time=02:00:00 \
        --wrap="$run lad --root \"\$FUEL_RISK_ROOT\" --index \"\$SLURM_ARRAY_TASK_ID\"")
fi
submit publish --dependency=afterok:"$lad" --cpus-per-task=1 --mem=12G --time=00:40:00 \
    --wrap="$run publish --root \"\$FUEL_RISK_ROOT\"" > /dev/null
cp "$receipt" logs/extension-jobs.tsv
cat "$receipt"
