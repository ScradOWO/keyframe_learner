#!/bin/bash
# Full M-OWODB study of the keyframe memory (4 tasks), run for both objectness scorers so neither waits for the scorer
# choice. Run on the login node from $KF_ROOT/code after the VOC check:
#     bash scripts/slurm/memory_full.sh K R GROWTH
# Submits, per scorer:
#   - the main memory run (threshold rule a)
#   - rule b runs for the memory and for every baseline
#   - the ablations: the other two K values, the other growth mode, and acceptance shares 0.80, 0.90 and 0.99
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-29. CS 7170 Advanced Perception.
set -e
cd /scratch/basak.r/keyframe/code
K=${1:?K}; R=${2:?r}; G=${3:?growth}
COMMON="--tasks 4 --obj-keep 1.0 --obj-alpha 0,0.25,0.5,0.75,1"
A="--account=cs7170.202710"
MEM="--methods keyframe --kf-r $R"
other_growth=$([ "$G" = dl ] && echo one || echo dl)
for obj in geom geom+feat; do
    tag=${obj/+/}
    O="--objectness $obj $COMMON"
    sbatch --parsable $A -t 12:00:00 scripts/slurm/baselines.sbatch $MEM --kf-K $K --kf-growth $G $O --name full_kf_${tag}
    sbatch --parsable $A -t 12:00:00 scripts/slurm/baselines.sbatch $MEM --kf-K $K --kf-growth $G $O --threshold heldout \
        --name full_kf_heldout_${tag}
    sbatch --parsable $A -t 23:50:00 scripts/slurm/baselines.sbatch --replay-mb 1,5,20 $O --threshold heldout \
        --name full_base_heldout_${tag}
    for k in 32 64 256; do
        [ $k = $K ] && continue
        sbatch --parsable $A -t 12:00:00 scripts/slurm/baselines.sbatch $MEM --kf-K $k --kf-growth $G $O --name abl_kf_K${k}_${tag}
    done
    sbatch --parsable $A -t 12:00:00 scripts/slurm/baselines.sbatch $MEM --kf-K $K --kf-growth $other_growth $O \
        --name abl_kf_${other_growth}_${tag}
    for acc in 0.80 0.90 0.99; do
        sbatch --parsable $A -t 12:00:00 scripts/slurm/baselines.sbatch $MEM --kf-K $K --kf-growth $G $O --accept $acc \
            --name abl_kf_accept${acc}_${tag}
    done
done
