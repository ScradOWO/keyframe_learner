#!/bin/bash
# Label-noise sweep: how much each method loses when a share of the learning boxes is mislabelled or dropped.
# Run on the login node from $KF_ROOT/code:
#     bash scripts/slurm/noise_sweep.sh K R GROWTH
# Submits, per seed, one clean run and one run per (noise kind, noise share), for the keyframe memory and for the baselines.
# Settings (environment):
#     TASKS=2                  tasks to learn (the noise acts on every task's learning boxes)
#     KINDS="uniform nearest"  uniform, nearest, missing (baselines/noise.py)
#     RATES="5 10 20"          percent of learning boxes corrupted; the clean run (0) is added automatically
#     SEEDS="0 1 2"            seeds; each also draws a different noise
#     BASELINES="ncm,slda,knn,linear_joint"
#     EXTRA="--max-test-shards 40"   extra arguments for run_baselines.py (e.g. the 2,000-image test subset)
#     TIME=12:00:00            SLURM time limit
#     DRY=1                    print the commands without submitting
# Summarise afterwards with: python experiments/summarize_noise.py $KF_ROOT/results --out noise.md
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
set -e
cd ${KF_CODE:-/scratch/basak.r/keyframe/code}
K=${1:?K}; R=${2:?r}; G=${3:?growth}
TASKS=${TASKS:-2}; KINDS=${KINDS:-"uniform nearest"}; RATES=${RATES:-"5 10 20"}; SEEDS=${SEEDS:-"0 1 2"}
BASELINES=${BASELINES:-ncm,slda,knn,linear_joint}; TIME=${TIME:-12:00:00}; DRY=${DRY:-0}
A="--account=cs7170.202710"
COMMON="--tasks $TASKS --objectness geom --obj-keep 1.0 --obj-alpha 0,0.25,0.5,0.75,1 $EXTRA"
KF="--methods keyframe --kf-K $K --kf-r $R --kf-growth $G"
BASE="--methods $BASELINES"

submit() {  # submit NAME SEED ARGS...
    local name=$1 seed=$2; shift 2
    if [ "$DRY" = 1 ]; then
        echo "sbatch $A -t $TIME scripts/slurm/baselines.sbatch $* $COMMON --seed $seed --name $name"
    else
        sbatch --parsable $A -t $TIME scripts/slurm/baselines.sbatch "$@" $COMMON --seed $seed --name $name
    fi
}

for s in $SEEDS; do
    submit noise_kf_clean   $s $KF
    submit noise_base_clean $s $BASE
    for kind in $KINDS; do
        for p in $RATES; do
            frac=$(awk "BEGIN{print $p/100}")
            submit noise_kf_${kind}_p${p}   $s $KF   --label-noise $frac --noise-kind $kind
            submit noise_base_${kind}_p${p} $s $BASE --label-noise $frac --noise-kind $kind
        done
    done
done
