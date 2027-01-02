#!/bin/bash
#SBATCH --partition=A40short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=none
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -euo pipefail
export PATH=/usr/bin:/bin
runtime=$1
stage=$2
deps=$3
run_id=$4
segment=$5
if [[ -z "${SLURM_JOB_ID:-}" || $(hostname -s) != node-* ||
      ! "$run_id" =~ ^fresh-e5-(mse|nll|hybrid)-[a-z0-9][a-z0-9-]*$ || ! "$segment" =~ ^[1-9][0-9]*$ ]]; then
    exit 1
fi
arm=${run_id#fresh-e5-}
arm=${arm%%-*}
root=/home/s92aabba/andi-runs/e5
run="$root/$run_id"
attempt=$(printf 'segment-%02d' "$segment")
outcome=$(/usr/bin/python3 - "$run" "$attempt" "$stage/source.json" <<'PY'
import json
from pathlib import Path
import sys

root, current, expected = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
attempt = root / 'attempts' / current
if json.loads((root / 'source.json').read_text()) != json.loads(expected.read_text()):
    raise SystemExit('Wrong E5 training source')
run = json.loads((root / 'run.json').read_text())
train = run['configuration']['training']
slices = run['configuration']['experiment']['expected_training_slices']
batch = train['batch_size']
budget = (slices + batch - 1) // batch * train['epochs']
segment = json.loads((attempt / 'segment.json').read_text())
progress = json.loads((root / 'progress.json').read_text())
if (not 0 <= segment['previous_step'] < segment['step'] <= segment['target'] == budget or
        segment['finished'] != (segment['step'] == segment['target']) or
        progress['step'] != segment['step'] or progress['target'] != segment['target'] or
        Path(progress['checkpoint']).resolve() != attempt / 'recovery.pt' or not (attempt / 'recovery.pt').is_file()):
    raise SystemExit('No verified E5 progress or inconsistent completion')
if segment['finished']:
    complete = json.loads((root / 'completed.json').read_text())
    checkpoint = root / 'selected-ema.pt'
    if (any(complete[key] != value for key, value in segment.items()) or
            Path(complete['checkpoint']).resolve() != checkpoint or not checkpoint.is_file()):
        raise SystemExit('Missing selected E5 checkpoint')
    print('evaluate')
else:
    if (root / 'completed.json').exists():
        raise SystemExit('Stale E5 continuation')
    print('continue')
PY
)
exec 9>"$run/slurm/dispatch-$attempt.lock"
flock -n 9
test ! -e "$run/slurm/next-$attempt.txt"
if [[ "$outcome" == evaluate ]]; then
    eval_id="$run_id-eval"
    mkdir -p "$root/$eval_id/slurm"
    sbatch --parsable --job-name="e5-eval-$arm" --output="$root/$eval_id/slurm/%j.log" \
        "$runtime/slurm/e5-final-eval.sbatch" "$runtime" "$deps" "run.run_id=$eval_id" \
        run.attempt_id=first run.evaluation_id=selected-ema "run.source_file=$stage/source.json" \
        "experiment.training_run=$run_id" "experiment.arm=$arm" | tee "$run/slurm/next-$attempt.txt"
else
    bash "$runtime/slurm/e5-submit-arm.sh" "$runtime" "$stage" "$deps" "$run_id" "$((segment + 1))" \
        | tee "$run/slurm/next-$attempt.txt"
fi
