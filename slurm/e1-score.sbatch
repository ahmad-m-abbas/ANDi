#!/bin/bash
#SBATCH --job-name=andi-e1-score
#SBATCH --partition=A40short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
exec /bin/bash -l -s -- "$@" <<'BENDER'
set -eo pipefail
runtime=${1:?Pass frozen runtime}
phase=${2:?Pass select or score}
output=${3:?Pass external output directory}
shift 3
case "$phase" in select|score|candidate-score|range-pilot-cpu|range-cpu) ;; *) exit 2 ;; esac
cd "$runtime"
source slurm/environment.sh
python -u -m experiments.e1 "$phase" --config conf/e1.yml --output "$output" "$@"
BENDER
