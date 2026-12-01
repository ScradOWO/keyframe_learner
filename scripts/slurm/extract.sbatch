#!/bin/bash
# SAM + DINOv2 extraction, resumable. Submit as an array so workers share a queue:
#   sbatch --array=0-7 --export=ALL,QUEUE=q0_test scripts/slurm/extract.sbatch
# Killed or timed-out workers lose at most one shard; resubmitting the same command resumes.
#SBATCH --job-name=kf-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=07:50:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/extract_%x_%A_%a.log
set -e
source ${KF_ROOT:-/scratch/basak.r/keyframe}/code/scripts/slurm/common.sh
cd $KF_ROOT/code
$PY pipeline/extract.py --queue ${QUEUE:?set QUEUE} --worker ${SLURM_ARRAY_TASK_ID} --workers ${SLURM_ARRAY_TASK_COUNT} ${EXTRA}
