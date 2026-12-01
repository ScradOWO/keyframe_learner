#!/bin/bash
# Progress of a teammate's extraction bundle: shards done, jobs in the queue, last lines of the logs.
#     bash /scratch/$USER/keyframe/status.sh
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
KF_ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$KF_ROOT"
total=$(grep -c . shards.txt)
done_n=$(ls cache/q3_coco 2>/dev/null | grep -c '\.done$')
echo "shards done: $done_n of $total"
echo
squeue -u "$USER" -o "%.14i %.12P %.9j %.9T %.10M %.10l %R" | grep -E "JOBID|kfb-" || echo "no jobs queued"
echo
for f in $(ls -t logs/*.log 2>/dev/null | head -3); do echo "== $f"; tail -2 "$f"; done
if grep -l -iE "error|traceback|DependencyNeverSatisfied" logs/*.log >/dev/null 2>&1; then
    echo; echo "Some log mentions an error; send the log file names above to Romit."
fi
