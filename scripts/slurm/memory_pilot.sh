#!/bin/bash
# VOC check (task 1, VOC 2007 test images): the keyframe-memory sweep plus reference baselines, with both objectness
# scorers. Run on the login node from $KF_ROOT/code; it only submits CPU jobs.
#     bash scripts/slurm/memory_pilot.sh            # 12 memory configurations x 2 scorers + 2 reference jobs
# Pick the configuration afterwards with experiments/pick_config.py memory (calibration columns only).
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-29. CS 7170 Advanced Perception.
set -e
cd /scratch/basak.r/keyframe/code
COMMON="--tasks 1 --test-source voc07 --obj-keep 1.0 --obj-alpha 0,0.25,0.5,0.75,1"
A="--account=cs7170.202710 -t 03:00:00"
for obj in geom geom+feat; do
    tag=${obj/+/}
    for K in 32 64 256; do
        for r in 8 16; do
            for g in dl one; do
                sbatch --parsable $A scripts/slurm/baselines.sbatch --methods keyframe --kf-K $K --kf-r $r --kf-growth $g \
                    --objectness $obj $COMMON --name pilot_kf_K${K}_r${r}_${g}_${tag}
            done
        done
    done
    sbatch --parsable $A scripts/slurm/baselines.sbatch --methods ncm,slda,knn,linear_joint --objectness $obj $COMMON \
        --name pilot_ref_${tag}
done
