#!/bin/bash
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
# Unknown -> labeled on the local COCO crops: tasks 2-4 learned from simulated-teacher cluster labels instead of ground truth.
#     bash scripts/promote_local_sweep.sh SRC_FEATS OUT_DIR
# Per (clusters, budget, seed) it runs
#     scripts/promote_feats.py        copy of SRC_FEATS in OUT_DIR/feats/<run>/ with cluster-named labels for tasks 2-4
#     coco-inc                        the memory learns the 4 tasks and exports memory_inc1..4.bin
#     scripts/cil_baselines.py        memory and the baselines on those labels; table saved to OUT_DIR/<run>.txt
# plus one clean run (clean_s0.txt, the ground-truth labels) to compare against. Share OUT_DIR with scripts/noise_local_sweep.sh
# and the clean run is done once.
# Settings (environment):
#     KS="20 40"        clusters per task (a task has 20 classes: 40 over-clusters, so the teacher names several clusters twice)
#     BUDGETS="5 0"     examples the teacher looks at per cluster (0 = all)
#     SEEDS="0 1 2"     seeds of the clustering and of the teacher's draw
#     LABEL_CLUSTERS=   name only this many biggest clusters per task (unset = all)
#     PY=.venv/bin/python   DRY=1 prints the commands only
# Summarise with: python experiments/summarize_promote_local.py OUT_DIR --out promote_local.md
set -e
cd "$(dirname "$0")/.."
SRC=${1:?feature folder, e.g. datasets/coco/feats}
OUT=${2:?output folder}
KS=${KS:-"20 40"}
BUDGETS=${BUDGETS:-"5 0"}
SEEDS=${SEEDS:-"0 1 2"}
LABEL_CLUSTERS=${LABEL_CLUSTERS:-}
PY=${PY:-.venv/bin/python}
DRY=${DRY:-0}
# Preserve arguments literally, including feature paths containing spaces.
run() {
    if [ "$DRY" = 1 ]; then
        printf '%q ' "$@"
        echo
    else "$@"; fi
}
if [ "$DRY" != 1 ]; then mkdir -p "$OUT/feats"; fi

one() { # one NAME PROMOTE_ARGS...   (no arguments: the clean reference)
    local name=$1 dst="$OUT/feats/$1"; shift
    [ -s "$OUT/$name.txt" ] && {
        echo "skip $name (done)"; return
    }
    if [ $# -gt 0 ]; then
        run "$PY" scripts/promote_feats.py "$SRC" "$dst" "$@"
    else
        run "$PY" scripts/noise_feats.py "$SRC" "$dst" --noise 0
    fi
    run env KF_FEATS="$dst" cargo run --release --locked --offline --manifest-path local_coco/Cargo.toml --
    # Publish a completed table only after every classifier has finished.
    if [ "$DRY" = 1 ]; then
        run env COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py
    else
        COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py >"$OUT/$name.partial"
        mv "$OUT/$name.partial" "$OUT/$name.txt"
    fi
}

one clean_s0
for k in $KS; do
    for b in $BUDGETS; do
        for s in $SEEDS; do
            one promote_k${k}_b${b}_s${s} --k $k --budget $b --seed $s ${LABEL_CLUSTERS:+--label-clusters $LABEL_CLUSTERS}
        done
    done
done
