#!/bin/bash
set -euo pipefail
runtime=$1
stage=$2
deps=$3
run_id=$4
segment=$5
if [[ ! "$run_id" =~ ^fresh-e5-(mse|nll|hybrid)-[a-z0-9][a-z0-9-]*$ || ! "$segment" =~ ^[1-9][0-9]*$ ]]; then
    exit 1
fi
arm=${run_id#fresh-e5-}
arm=${arm%%-*}
run="/home/s92aabba/andi-runs/e5/$run_id"
attempt=$(printf 'segment-%02d' "$segment")
mkdir -p "$run/slurm"
exec 9>"$run/slurm/submission-$attempt.lock"
flock -n 9
test ! -e "$run/slurm/$attempt-job.txt"
test -s "$stage/source.json"
job=$(sbatch --parsable --job-name="e5-$arm-$segment" --output="$run/slurm/%j.log" \
    "$runtime/slurm/e5-train.sbatch" "$runtime" "$deps" "run.run_id=$run_id" "run.attempt_id=$attempt" \
    run.evaluation_id=unused "run.source_file=$stage/source.json" "experiment.arm=$arm")
job=${job%%;*}
printf '%s\n' "$job" | tee "$run/slurm/$attempt-job.txt"
sbatch --parsable --dependency="afterok:$job" --kill-on-invalid-dep=yes --job-name="e5-check-$arm-$segment" \
    --output="$run/slurm/check-%j.log" "$runtime/slurm/e5-dispatch.sbatch" "$runtime" "$stage" "$deps" "$run_id" "$segment" \
    | tee "$run/slurm/$attempt-dispatch.txt"
