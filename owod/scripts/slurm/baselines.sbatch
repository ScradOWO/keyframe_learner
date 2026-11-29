#!/bin/bash
# Baselines on the shared cache, CPU only. Arguments after the script name go to baselines/run_baselines.py:
#   sbatch scripts/slurm/baselines.sbatch --tasks 1 --max-test-shards 40 --replay-mb 1,5 --name smoke
# (Not through --export: a comma inside the value, as in "1,5", splits SLURM's export list.)
# For the full run with 1-NN over all of COCO, use a GPU partition instead (sbatch -p gpu --gres=gpu:1 ...).
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-24. CS 7170 Advanced Perception.
#SBATCH --job-name=kf-base
#SBATCH --partition=courses
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/baselines_%j.log
set -e
source /scratch/basak.r/keyframe/code/scripts/slurm/common.sh
export KF_RESULTS=$KF_ROOT/results   # outside code/, so syncing code never touches results
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
cd $KF_ROOT/code
$PY baselines/run_baselines.py "$@"
