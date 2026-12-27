#!/bin/bash
set -eo pipefail
experiment_module=$1
device=$2
runtime=${3:?Pass pinned source path}
dependencies=${4:?Pass isolated infrastructure dependency directory}
shift 4

cd "$runtime"
source slurm/environment.sh
test -d "$dependencies"
export PYTHONPATH="$dependencies:$PYTHONPATH"
if [[ $device == cuda ]]; then
    nvidia-smi --query-gpu=name,ecc.errors.uncorrected.volatile.total --format=csv
fi
exec python -u -m "$experiment_module" "$@"
