#!/bin/bash
# Download SAM ViT-B and DINOv2 ViT-B/14 weights into $KF_ROOT/weights (needs internet, so offline mode stays off).
#SBATCH --job-name=kf-weights
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/weights_%j.log
set -e
export KF_ROOT=/scratch/basak.r/keyframe
export HF_HOME=$KF_ROOT/hf
module load python/3.13.5 2>/dev/null
$KF_ROOT/env/venv/bin/python $KF_ROOT/code/pipeline/download_weights.py
