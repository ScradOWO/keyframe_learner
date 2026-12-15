#!/bin/bash
# Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-15 · CS 7170 Advanced Perception
#SBATCH --job-name=kf-base
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -eu
cd "${SLURM_SUBMIT_DIR:?}"
export KF_RESULTS="${KF_RESULTS:-${KF_ROOT:?set KF_ROOT to the shared cache}/results}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
"${PY:-.venv/bin/python}" baselines/run_baselines.py "$@"
