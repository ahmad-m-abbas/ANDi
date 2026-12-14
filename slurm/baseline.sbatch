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
checkpoint=${4:-/home/s92aabba/ANDi-bender/checkpoints/232_ema_ckpt.pt}
data=${5:-/home/s92aabba/ANDi-bender/data/BraTS21}
cd "$runtime"
source slurm/environment.sh
nvidia-smi --query-gpu=name,ecc.errors.uncorrected.volatile.total --format=csv
python -u -m andi.runtime.bender "$phase" --run-id "$run_id" --checkpoint "$checkpoint" --data "$data" --wandb offline
BENDER
