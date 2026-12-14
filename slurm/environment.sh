#!/bin/bash
set -eo pipefail
module purge
unset PYTHONPATH PYTHONHOME
module unuse /software/easybuild-AMD_A100/modules/all
module use /software/easybuild-INTEL_A40/modules/all
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
source /home/s92aabba/venvs/andi/bin/activate
andi_site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONPATH="$andi_site_packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export ACCELERATE_MIXED_PRECISION=no
export WANDB_BASE_URL=https://api.forge.coreweave.com
