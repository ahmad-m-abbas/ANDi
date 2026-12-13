#!/bin/bash
#SBATCH --job-name=andi-baseline
#SBATCH --partition=A40short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --exclude=node-02
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
exec /bin/bash -l -s -- "$@" <<'BENDER'
set -eo pipefail
runtime=${1:?Pass source checkout path}
phase=${2:?Pass preflight or evaluate}
run_id=${3:?Pass new run identity}
gate=${4:--}
protocol=${5:-author-evaluation}
slice_batch=${6:-155}
cd "$runtime"
source slurm/environment.sh
mountpoint -q /local/nvme
nvidia-smi -i "${SLURM_JOB_GPUS:?Single allocated GPU identity is required}" --query-gpu=name,ecc.errors.uncorrected.volatile.total --format=csv
gate_arguments=()
if [[ "$phase" == evaluate ]]; then
    test "$gate" != -
    gate_arguments=(--gate "$gate")
fi
python -u -m andi.runtime.baseline "$phase" --config conf/baseline.json --run-id "$run_id" --protocol "$protocol" --slice-batch "$slice_batch" --wandb offline "${gate_arguments[@]}"
BENDER
