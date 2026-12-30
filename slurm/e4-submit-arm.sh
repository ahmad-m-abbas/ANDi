#!/bin/bash
set -euo pipefail
runtime=$1
stage=$2
deps=$3
arm=$4
segment=$5
run="/home/s92aabba/andi-runs/e4/$arm"
if [[ "$arm" != fresh-e4-baseline-* && "$arm" != fresh-e4-augmentation-* && "$arm" != fresh-e4-consistency-* ]]; then
    exit 1
fi
variant=${arm#fresh-e4-}
variant=${variant%%-*}
attempt=$(printf 'segment-%02d' "$segment")
mkdir -p "$run/slurm"
if [[ "$segment" == 1 ]]; then
    mkdir "$run/initial-submission"
fi
test ! -e "$run/slurm/$attempt-job.txt"
job=$(sbatch --parsable --job-name="e4-$variant-$segment" --partition=A100medium --nodes=1 --ntasks=1 --gres=gpu:1 \
    --cpus-per-task=4 --mem=48G --time=24:00:00 --output="$run/slurm/%j.log" \
    "$runtime/slurm/e4-train.sbatch" "$runtime" "$deps" "run.run_id=$arm" "run.attempt_id=$attempt" \
    run.evaluation_id=unused "run.source_file=$stage/source.json" "experiment.arm=$variant")
job=${job%%;*}
printf '%s\n' "$job" | tee "$run/slurm/$attempt-job.txt"
sbatch --parsable --dependency="afterok:$job" --kill-on-invalid-dep=yes --job-name="e4-dispatch-$variant-$segment" \
    --partition=A40short --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:05:00 \
    --output="$run/slurm/dispatch-%j.log" "$runtime/slurm/e4-dispatch.sbatch" "$runtime" "$stage" "$deps" "$arm" "$segment" \
    | tee "$run/slurm/$attempt-dispatch.txt"
