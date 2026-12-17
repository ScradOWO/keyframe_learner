#!/usr/bin/env bash
# Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
# Full published test list, with the existing pilot training and calibration split.
set -euo pipefail
cd "$(dirname "$0")/.."
export KF_ROOT="$PWD/datasets/ore_full_test" KF_RESULTS="$PWD/results/full_test"
export TMPDIR="$PWD/results/work/tmp" XDG_CACHE_HOME="$PWD/results/work/cache"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HOME="$XDG_CACHE_HOME" HF_HOME="$XDG_CACHE_HOME/hf" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$KF_RESULTS"
exec 9>"$KF_RESULTS/lock"
flock -n 9 || {
    echo "Another full test is running." >&2; exit 1
}
[[ -x memory/target/release/kfmem ]] || {
    echo "Missing memory/target/release/kfmem" >&2; exit 1
}
exec > >(tee -a "$KF_RESULTS/progress.log")
trap 'echo "Stopped. Rerun bash experiments/full_test.sh to resume."' INT
echo "[$(date)] Phase 1/3 | Full ORE test set, pilot training | Resume enabled"
.venv/bin/python pipeline/extend_test.py

# A run is reusable only once its final log record exists. An interrupted job gets a new run directory.
jobs=(fullwidth:0 ref:0 simple:0 knn:0 linear:0 fullwidth:1 ref:1 linear:1 fullwidth:2 ref:2 linear:2)
for i in "${!jobs[@]}"; do
    job=${jobs[i]%:*}
    seed=${jobs[i]#*:}
    echo "[$(date)] Phase 2/3 | Job $((i + 1))/${#jobs[@]} | $job seed $seed"
    logs=("$KF_RESULTS"/*_"$job"_s"$seed"/run.log)
    last=${logs[-1]}
    if [[ -s $last && -s ${last%/*}/metrics.csv && -s ${last%/*}/per_class.csv ]] && grep -q '^done in ' "$last"; then
        echo "Already completed, skipping."
        continue
    fi
    bash experiments/local_study.sh "$job" "$seed" --full-test
done

echo "[$(date)] Phase 3/3 | Verifying coverage, seeds, replay budgets and paired comparisons"
.venv/bin/python experiments/local_tables.py "$KF_RESULTS" --full-test
echo "Finished. Share results/full_test/tables/study.csv and results/full_test/tables/coverage.csv"
