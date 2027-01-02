#!/bin/bash
set -eo pipefail
module purge
unset PYTHONPATH PYTHONHOME
if [[ ${ANDI_MODULE_FAMILY:-a40} == a100 ]]; then
    module unuse /software/easybuild-INTEL_A40/modules/all
    module use /software/easybuild-AMD_A100/modules/all
    andi_environment=/home/s92aabba/venvs/andi-a100
else
    module unuse /software/easybuild-AMD_A100/modules/all
    module use /software/easybuild-INTEL_A40/modules/all
    andi_environment=/home/s92aabba/venvs/andi
fi
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source "$andi_environment/bin/activate"
andi_site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONPATH="$andi_site_packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export ACCELERATE_MIXED_PRECISION=no
export WANDB_BASE_URL=https://api.forge.coreweave.com
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/andi-bender-$(id -u)"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
mkdir -p "$WANDB_CACHE_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
