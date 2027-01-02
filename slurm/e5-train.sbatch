#!/bin/bash
#SBATCH --partition=A100medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
HOME=$(getent passwd "$(id -u)" | cut -d: -f6)
export HOME="${HOME:?Missing account home directory}"
export ANDI_MODULE_FAMILY=a100 WANDB_MODE=disabled
exec /bin/bash -l -- "${1:?Pass pinned source path}/slurm/experiment.sh" \
    experiments.e5_train cuda "$1" "${2:?Pass isolated Hydra dependencies}" "${@:3}"
