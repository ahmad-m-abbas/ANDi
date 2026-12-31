#!/bin/bash
#SBATCH --job-name=andi-checkpoint
#SBATCH --partition=A40short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --signal=B:INT@120
#SBATCH --exclude=node-02
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
exec /bin/bash -l -- "${1:?Pass pinned source path}/slurm/experiment.sh" \
    experiments.checkpoint_transfer cuda "$1" "${2:?Pass isolated infrastructure dependency directory}" \
    "${@:3}"
