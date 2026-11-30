#!/bin/bash
# Builds the keyframe memory (memory/) on a CPU node and runs its tests and the Python tests:
#   sbatch scripts/slurm/memory_build.sbatch
# For a branch synced to its own folder: sbatch --export=ALL,KF_CODE=$KF_ROOT/code_thr scripts/slurm/memory_build.sbatch
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-29. CS 7170 Advanced Perception.
#SBATCH --job-name=kf-build
#SBATCH --account=cs7170.202710
#SBATCH --partition=courses
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/memory_build_%j.log
set -e
source /scratch/basak.r/keyframe/code/scripts/slurm/common.sh
cd $KF_CODE/memory
$CARGO_HOME/bin/cargo build --release --offline 2>&1 | tail -3
$CARGO_HOME/bin/cargo test --release --offline 2>&1 | grep -E "^test |test result"
cd $KF_CODE
$PY -m unittest discover -s tests 2>&1 | tail -4
