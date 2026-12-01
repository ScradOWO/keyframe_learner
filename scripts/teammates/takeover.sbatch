#!/bin/bash
# Runs a teammate's shard list on your own GPUs, but only if that teammate never started their bundle. Workers claim
# shards one at a time (extract.py --dynamic), so any number of jobs on any GPU types can share one list.
#     L="OWNER=kedari.d,LIST=$KF_ROOT/lists/darshan_shards.txt"
#     sbatch --export=ALL,$L,BUDGET=1400 scripts/teammates/takeover.sbatch                     # course partition, 24 h
#     sbatch -p sharing -t 1:00:00 --export=ALL,$L,BUDGET=52,RESUBMIT=1 scripts/teammates/takeover.sbatch
# Add --dependency=afterany:<job> to start one when your own jobs end. BUDGET (minutes) keeps a worker from starting
# a shard it cannot finish before the time limit. With RESUBMIT=1 the job queues a copy of itself while unclaimed
# shards remain, which keeps the 1 h sharing partition busy. It exits at once if the teammate has kfb- jobs in the
# queue or any finished shard in their cache. Output goes straight into the shared cache.
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
#SBATCH --job-name=kf-take
#SBATCH --account=cs7170.202710
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=c2204,c2205,c2207
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:50:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/take_%x_%j.log
set -e
source ${KF_ROOT:-/scratch/basak.r/keyframe}/code/scripts/slurm/common.sh
: ${OWNER:?set OWNER} ${LIST:?set LIST} ${BUDGET:?set BUDGET}
Q=$KF_ROOT/cache/q3_coco

# the teammate's run_extraction.sh gives us read access to their cache, so a started run is visible here
if squeue -h -u "$OWNER" -n kfb-setup,kfb-coco | grep -q . ||
   ls /scratch/$OWNER/keyframe/cache/q3_coco 2>/dev/null | grep -q '\.done$'; then
    echo "$(date): $OWNER has started their own run, nothing to take over"
    exit 0
fi
echo "$(date): $OWNER has not started; claiming shards from $LIST on $(hostname)"
cd $KF_ROOT/code
$PY pipeline/extract.py --queue q3_coco --shard-list "$LIST" --dynamic --time-budget-min "$BUDGET"

# section: queue the next copy if some shard is neither finished nor claimed by a live worker
if [ "${RESUBMIT:-0}" = 1 ]; then
    open=0
    for k in $(cat "$LIST"); do
        b=$Q/$(printf %06d "$k")
        [ -f $b.done ] && continue
        [ -f $b.claim ] && [ -z "$(find $b.claim -mmin +30)" ] && continue
        open=$((open + 1))
    done
    if [ $open -gt 0 ]; then
        sbatch -p "$SLURM_JOB_PARTITION" -t "$(squeue -h -j $SLURM_JOB_ID -o %l)" \
               --export=ALL,OWNER=$OWNER,LIST=$LIST,BUDGET=$BUDGET,RESUBMIT=1 \
               $KF_ROOT/code/scripts/teammates/takeover.sbatch
        echo "$open shards unclaimed: queued the next job"
    fi
fi
