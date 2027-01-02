#!/bin/bash
#SBATCH --partition=A40medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --exclude=node-02
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
HOME=$(getent passwd "$(id -u)" | cut -d: -f6)
export HOME="${HOME:?Missing account home directory}"
export WANDB_MODE=disabled
exec /bin/bash -l -- "${1:?Pass pinned source path}/slurm/experiment.sh" \
    experiments.e5_final_eval cuda "$1" "${2:?Pass isolated Hydra dependencies}" "${@:3}"
