#!/bin/bash
# Runs a teammate's share of the COCO feature extraction in their own scratch folder. On an Explorer login node:
#     bash /scratch/$USER/keyframe/run_extraction.sh             # first run, or to pick up after a failure
#     bash /scratch/$USER/keyframe/run_extraction.sh --restart   # cancel this bundle's jobs and submit them again
# It submits one CPU setup job (environment, weights, photos) and then two P100 extraction jobs on the course partition,
# each followed by a second job that continues if the first runs out of time. Already finished shards are never redone.
# It also lets the collecting teammate read the finished shards and the logs, and nothing else in this folder.
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
set -e
KF_ROOT=$(cd "$(dirname "$0")" && pwd)
export KF_ROOT
ACCOUNT=cs7170.202710
COLLECTOR=${COLLECTOR:-basak.r}                       # who copies the finished shards into the shared cache
PARTITION=${PARTITION:-courses-gpu}
GRES=${GRES:-gpu:p100:1}
TIME=${TIME:-23:50:00}
JOBS=2                                                 # the course partition runs 2 GPU jobs per person
cd "$KF_ROOT"

# section: refuse to double-submit
queued=$(squeue -u "$USER" -h -o "%i %j" | grep -E " kfb-(setup|coco)$" || true)
if [ -n "$queued" ]; then
    if [ "$1" = "--restart" ]; then
        echo "cancelling: $queued"
        squeue -u "$USER" -h -o "%A %j" | awk '$2 ~ /^kfb-(setup|coco)$/ {print $1}' | sort -u | xargs -r scancel
        sleep 3
    else
        echo "Jobs from this bundle are already queued or running:"; echo "$queued"
        echo "Check progress with: bash $KF_ROOT/status.sh   (or add --restart to cancel and resubmit)"
        exit 0
    fi
fi
total=$(grep -c . shards.txt)
done_n=$(ls cache/q3_coco 2>/dev/null | grep -c '\.done$' || true)
if [ "$done_n" -ge "$total" ]; then echo "All $total shards are done. Nothing to submit."; exit 0; fi

# section: folders, and read access for the collector only
mkdir -p logs data/raw cache/q3_coco
if [ "$COLLECTOR" != "$USER" ]; then
    setfacl -m "u:$COLLECTOR:x" "$(dirname "$KF_ROOT")" "$KF_ROOT"
    setfacl -R -m "u:$COLLECTOR:rX" cache logs
    find cache logs -type d -exec setfacl -d -m "u:$COLLECTOR:rX" {} +   # files created later inherit read access
fi

# section: submit setup, then the extraction jobs that wait for it
setup=$(sbatch --parsable --account=$ACCOUNT -o "$KF_ROOT/logs/setup_%j.log" --export="ALL,KF_ROOT=$KF_ROOT" \
        code/scripts/teammates/setup.sbatch)
echo "setup job $setup (environment, weights, photos; about 30 to 60 minutes)"
for i in $(seq 0 $((JOBS - 1))); do
    args=(--parsable --account=$ACCOUNT -p "$PARTITION" --gres="$GRES" --time="$TIME" --job-name=kfb-coco --array=0
          --export="ALL,KF_ROOT=$KF_ROOT,QUEUE=q3_coco,EXTRA=--shard-list $KF_ROOT/shards.txt --worker $i --workers $JOBS")
    first=$(sbatch "${args[@]}" -o "$KF_ROOT/logs/extract_${i}_%A.log" --dependency=afterok:$setup code/scripts/slurm/extract.sbatch)
    second=$(sbatch "${args[@]}" -o "$KF_ROOT/logs/extract_${i}_%A.log" --dependency=afterany:$first code/scripts/slurm/extract.sbatch)
    echo "extraction part $i: job $first, then $second if it needs more time"
done
echo
echo "$total shards to do, $done_n already done. Check progress any time with: bash $KF_ROOT/status.sh"
