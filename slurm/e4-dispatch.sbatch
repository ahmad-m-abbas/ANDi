#!/bin/bash
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -euo pipefail
export PATH=/usr/bin:/bin
runtime=$1
stage=$2
deps=$3
arm=$4
segment=$5
root=/home/s92aabba/andi-runs/e4
run="$root/$arm"
current=$(printf 'segment-%02d' "$segment")
result="$run/attempts/$current/segment.json"
test -s "$result"
state=$(/usr/bin/python3 - "$result" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    record = json.load(f)
if not (0 <= record['previous_step'] < record['step'] <= record['target'] == 252106):
    raise SystemExit('No verified progress or wrong update budget')
if record['finished'] != (record['step'] == record['target']):
    raise SystemExit('Completion differs from the update budget')
print('complete' if record['finished'] else 'continue')
PY
)
exec 9>"$run/dispatch-$current.lock"
flock -n 9
test ! -e "$run/dispatch-$current.txt"
if [[ "$state" == complete ]]; then
    test -s "$run/final-ema.pt"
    test -s "$run/completed.json"
    eval_run="$arm-final-eval"
    mkdir -p "$root/$eval_run/slurm"
    sbatch --parsable --partition=A40medium --time=12:00:00 --mem=64G \
        --output="$root/$eval_run/slurm/%j.log" "$runtime/slurm/e4-final-eval.sbatch" "$runtime" "$deps" \
        "run.run_id=$eval_run" run.attempt_id=first run.evaluation_id=final-ema \
        "run.source_file=$stage/source.json" "experiment.arm=$arm" | tee "$run/dispatch-$current.txt"
else
    bash "$runtime/slurm/e4-submit-arm.sh" "$runtime" "$stage" "$deps" "$arm" "$((segment + 1))" \
        | tee "$run/dispatch-$current.txt"
fi
