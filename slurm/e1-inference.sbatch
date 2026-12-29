#!/bin/bash
#SBATCH --job-name=andi-e1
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
runtime=${1:?Pass frozen runtime}
phase=${2:?Pass preflight, calibrate, validate, test or timing}
output=${3:?Pass external output directory}
shift 3
case "$phase" in preflight|calibrate|validate|test|timing|candidate-test|candidate-preflight|range-pilot-gpu|range-gpu|components) ;; *) exit 2 ;; esac
cd "$runtime"
source slurm/environment.sh
nvidia-smi --query-gpu=name,ecc.errors.uncorrected.volatile.total --format=csv
python -u -m experiments.e1 "$phase" --config conf/e1.yml --output "$output" "$@"
BENDER
