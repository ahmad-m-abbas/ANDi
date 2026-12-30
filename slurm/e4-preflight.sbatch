#!/bin/bash
#SBATCH --export=NIL
#SBATCH --chdir=/tmp
set -eo pipefail
export PATH=/usr/bin:/bin
exec /bin/bash -l -s -- "$@" <<'BENDER'
set -eo pipefail
runtime=${1:?Pass pinned source path}
dependencies=${2:?Pass isolated infrastructure dependency directory}
shift 2
HOME=$(getent passwd "$(id -u)" | cut -d: -f6)
export HOME="${HOME:?Missing account home directory}"
module purge
unset PYTHONPATH PYTHONHOME
module unuse /software/easybuild-INTEL_A40/modules/all
module use /software/easybuild-AMD_A100/modules/all
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source /home/s92aabba/venvs/andi-a100/bin/activate
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
test -d "$dependencies"
export PYTHONPATH="$dependencies:$site${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export WANDB_MODE=online WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_CONSOLE=off
export WANDB_DISABLE_GIT=true WANDB_X_DISABLE_STATS=true
cd "$runtime"
exec python -u -m experiments.e4_preflight "$@"
BENDER
