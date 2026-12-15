#!/bin/bash
# Labelling budget against accuracy: the top-N rows the audit screen flags get their true label (simulated reviewer), then the memory
# and the baselines learn from the corrected copy.
#     bash scripts/review_local_sweep.sh CLEAN_FEATS NOISY_ROOT OUT_DIR
# NOISY_ROOT holds the noise_feats copies (e.g. sweeps/feats/nearest_p20_s0) that already carry an audit screen_flags.tsv.
# Per (seed, N) it runs
#     scripts/review_feats.py          copy of the noisy folder with the top-N flagged rows corrected
#     cargo run ... manifold coco inc  the memory learns the 4 tasks from the copy (no screen)
#     scripts/cil_baselines.py         table saved to OUT_DIR/review_<kind>_p<rate>_n<N>_s<seed>.txt, plus review_..._.json
# The copy is deleted afterwards. Runs whose .txt exists are skipped.
# Settings (environment):
#     KIND=nearest  RATE=20  SEEDS="0 1 2"  NS="1000 2500 5000 10000 100000000"   (the last N reviews every flagged row)
#     CARGO_FLAGS="--no-default-features"  PY=.venv/bin/python  DRY=1 prints the commands only
# Summarise with: python experiments/summarize_review_local.py OUT_DIR --base NOISY_ROOT_PARENT --out review_local.md
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception.
set -e
cd "$(dirname "$0")/.."
CLEAN=${1:?clean feature folder}; ROOT=${2:?folder with the noisy copies}; OUT=${3:?output folder}
KIND=${KIND:-nearest}; RATE=${RATE:-20}; SEEDS=${SEEDS:-"0 1 2"}; NS=${NS:-"1000 2500 5000 10000 100000000"}
CARGO_FLAGS=${CARGO_FLAGS---no-default-features}; PY=${PY:-.venv/bin/python}; DRY=${DRY:-0}
run() { if [ "$DRY" = 1 ]; then echo "$*"; else eval "$*"; fi; }
mkdir -p "$OUT/feats"
for s in $SEEDS; do
    for n in $NS; do
        name=review_${KIND}_p${RATE}_n${n}_s${s}; dst="$OUT/feats/$name"
        [ -s "$OUT/$name.txt" ] && { echo "skip $name (done)"; continue; }
        run "rm -rf '$dst'"
        run "$PY scripts/review_feats.py '$CLEAN' '$ROOT/${KIND}_p${RATE}_s${s}' '$dst' --top $n"
        run "KF_FEATS='$dst' cargo run --release $CARGO_FLAGS -- manifold coco inc"
        run "COCO_FEATS_OUT='$dst' $PY scripts/cil_baselines.py > '$OUT/$name.txt'"
        run "cp '$dst/review.json' '$OUT/$name.json'"
        run "rm -rf '$dst'"
        echo "done $name"
    done
done
