#!/bin/bash
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
# Label-noise sweep on the local COCO crops: noisy copy of the feature folder -> keyframe memory -> class-incremental table.
#     bash scripts/noise_local_sweep.sh SRC_FEATS OUT_DIR
# Per (kind, rate, seed) it runs
#     scripts/noise_feats.py          noisy copy of SRC_FEATS in OUT_DIR/feats/<run>/
#     coco-inc                        the memory learns the 4 tasks (KF_FEATS = that copy) and exports memory_inc1..4.bin
#     scripts/cil_baselines.py        memory and the baselines on the same labels; table saved to OUT_DIR/<run>.txt
# plus one clean run (clean_s0.txt). The learners are seeded alike in every run, so only the noise draw varies by seed.
# Settings (environment):
#     KINDS="uniform nearest"   uniform, nearest, missing (baselines/noise.py)
#     RATES="5 10 20"           percent of each task's labelled objects
#     SEEDS="0 1 2"
#     SCREEN=audit              also run the learn-time label screen (audit | drop | relabel; extra settings in SCREEN_ARGS,
#                               e.g. "margin=20 warm=30"). An audit run also writes OUT/<run>.screen.md, the screen's
#                               precision and recall against the injector's truth (scripts/screen_report.py)
#     PY=.venv/bin/python
#     DRY=1                     print the commands only
# Summarise with: python experiments/summarize_noise_local.py OUT_DIR --out noise_local.md
set -e
cd "$(dirname "$0")/.."
SRC=${1:?feature folder, e.g. datasets/coco/feats}
OUT=${2:?output folder}
KINDS=${KINDS:-"uniform nearest"}
RATES=${RATES:-"5 10 20"}
SEEDS=${SEEDS:-"0 1 2"}
PY=${PY:-.venv/bin/python}
DRY=${DRY:-0}
SCREEN=${SCREEN:-}
SCREEN_ARGS=${SCREEN_ARGS:-}
# Preserve arguments literally, including feature paths containing spaces.
run() {
    if [ "$DRY" = 1 ]; then
        printf '%q ' "$@"
        echo
    else "$@"; fi
}
if [ "$DRY" != 1 ]; then mkdir -p "$OUT/feats"; fi

one() { # one NAME NOISE KIND SEED
    local name=$1 p=$2 kind=$3 seed=$4 dst="$OUT/feats/$1"
    [ -s "$OUT/$name.txt" ] && {
        echo "skip $name (done)"; return
    }
    run "$PY" scripts/noise_feats.py "$SRC" "$dst" --noise "$p" --kind "$kind" --seed "$seed"
    read -ra args <<<"$SCREEN_ARGS"
    if [ -n "$SCREEN" ]; then args+=("screen=$SCREEN"); fi
    run env KF_FEATS="$dst" cargo run --release --locked --offline --manifest-path local_coco/Cargo.toml -- "${args[@]}"
    if [ "$SCREEN" = audit ] && [ "$p" != 0 ] && [ "$kind" != missing ]; then
        run "$PY" scripts/screen_report.py "$SRC" "$dst" --out "$OUT/$name.screen.md"
    fi
    # Publish a completed table only after every classifier has finished.
    if [ "$DRY" = 1 ]; then
        run env COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py
    else
        COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py >"$OUT/$name.partial"
        mv "$OUT/$name.partial" "$OUT/$name.txt"
    fi
}

one clean_s0 0 uniform 0
for kind in $KINDS; do
    for p in $RATES; do
        for s in $SEEDS; do
            one ${kind}_p${p}_s${s} $(awk "BEGIN{print $p/100}") $kind $s
        done
    done
done
