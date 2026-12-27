#!/bin/bash
#SBATCH --job-name=andi-e3-inference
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
exec /bin/bash -l -s -- "$@" <<'BENDER'
set -eo pipefail
runtime=${1:?Pass pinned source path}
dependencies=${2:?Pass isolated infrastructure dependency directory}
shift 2
cd "$runtime"
source slurm/environment.sh
test -d "$dependencies"
export PYTHONPATH="$dependencies:$PYTHONPATH"
nvidia-smi --query-gpu=name,ecc.errors.uncorrected.volatile.total --format=csv
exec python -u -m experiments.e3 "$@"
BENDER
