#!/usr/bin/env bash
# Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
# Run from the repository root after pipeline/local_pilot.py build.
set -euo pipefail
export KF_ROOT="$PWD/datasets/ore_pilot" KF_RESULTS="${KF_RESULTS:-$PWD/results/local}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
test_shards=45
obj_shards=95
extra=()
if [[ ${3:-} == --full-test ]]; then
    export KF_ROOT="$PWD/datasets/ore_full_test" KF_RESULTS="$PWD/results/full_test"
    test_shards=$((45 + 6871))
    extra=(--require-full-test)
fi
queues=(q2_t1:95 q1_val:27 q0_test:"$test_shards" q3_coco:72)
if [[ ${3:-} == --explorer ]]; then
    export KF_ROOT="$PWD/datasets/ore_explorer" KF_RESULTS="$PWD/results/explorer"
    queues=(q2_t1:312 q1_val:80 q0_test:183 q3_coco:1910)
    obj_shards=60
    extra=(--require-full-test)
fi
mkdir -p "$KF_RESULTS"
for entry in "${queues[@]}"; do
    files=("$KF_ROOT/cache/${entry%:*}"/*.done)
    if [[ ${#files[@]} != "${entry#*:}" ]]; then
        echo "Incomplete cache $entry" >&2; exit 1
    fi
done
# The reference is raw:s95 (share=.95) with equal geometric weights. Alpha=1 ranks solely by objectness.
run_model() {
    local name=$1 methods=$2 alpha=$3
    shift 3
    .venv/bin/python baselines/run_baselines.py --methods "$methods" --objectness geom+feat --obj-train-shards "$obj_shards" \
        --obj-keep 1 --obj-alpha "$alpha" --fixed-alpha --kf-K 256 --tasks 4 --name "$name" --seed "$seed" "${extra[@]}" "$@"
}
# Independent jobs may be launched separately. A replay job needs its own seed's finished reference first.
seed=${2:-0}
case "$1" in
    ref) run_model ref keyframe 0.5,1 ;;
    simple) run_model simple ncm,slda 0.5,1 ;;
    knn | ncm | slda | linear_joint | linear_ft) run_model "$1" "$1" 0.5,1 ;;
    linear | linear_replay)
        refs=("$KF_RESULTS"/*_ref_s"$seed"/metrics.csv)
        if [[ ${3:-} == --full-test ]]; then refs=("${refs[-1]}"); fi
        [[ ${#refs[@]} == 1 ]] || {
            echo "Expected one reference run per seed" >&2; exit 1
        }
        methods=linear_replay
        if [[ $1 == linear ]]; then methods=linear_joint,linear_ft,linear_replay; fi
        run_model "$1" "$methods" 0.5,1 --match-replay "${refs[0]}"
        ;;
    K32 | K64) run_model "$1" keyframe 0.5 --kf-K "${1#K}" ;;
    one) run_model one keyframe 0.5 --kf-growth one ;;
    q4 | q8) run_model "$1" keyframe 0.5 --kf-q "${1#q}" ;;
    fullwidth) run_model fullwidth keyframe 0.5 --kf-K 768 --kf-q 4 ;;
    rules) run_model rules keyframe 0.5 --rules raw:hmean,margin:hmean,null:hmean ;;
    cost) .venv/bin/python experiments/add_class_cost.py --local-study \
        --kf-run "$KF_RESULTS"/*_ref_s0 --base-run "$KF_RESULTS"/*_linear_s0 ;;
    *)
        echo "Choose ref, simple, ncm, slda, knn, linear, linear_joint, linear_ft, linear_replay, K32, K64, one, q4, q8, fullwidth, rules or cost" >&2; exit 1
        ;;
esac
