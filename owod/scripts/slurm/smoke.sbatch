#!/bin/bash
# Timing smoke test: 2 shards of 10 images on one GPU, written to a scratch cache that is deleted afterwards.
#SBATCH --job-name=kf-smoke
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/smoke_%j.log
set -e
source /scratch/basak.r/keyframe/code/scripts/slurm/common.sh
export KF_ROOT_CACHE_TEST=1
cd $KF_ROOT/code
nvidia-smi -L || true
$PY -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(), torch.cuda.get_device_name(0))"
$PY pipeline/extract.py --queue q0_test --shard-size 10 --limit-shards 2 --worker 0 --workers 1 --cache-suffix ${SUFFIX:-_smoke} ${EXTRA}
