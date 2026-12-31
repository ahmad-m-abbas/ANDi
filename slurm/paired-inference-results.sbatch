#!/bin/bash
#SBATCH --job-name=andi-paired-summary
#SBATCH --partition=A40short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --signal=B:INT@120
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
exec /bin/bash -l -- "${1:?Pass pinned source path}/slurm/experiment.sh" \
    experiments.paired_inference_results cpu "$1" "${2:?Pass isolated infrastructure dependency directory}" \
    "${@:3}"
