#!/bin/bash
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-15. CS 7170 Advanced Perception.
# Labelling budget against accuracy: the top-N rows the audit screen flags get their true label (simulated reviewer), then the memory
# and the baselines learn from the corrected copy.
#     bash scripts/review_local_sweep.sh CLEAN_FEATS NOISY_ROOT OUT_DIR
# NOISY_ROOT holds the noise_feats copies (e.g. sweeps/feats/nearest_p20_s0) that already carry an audit screen_flags.tsv.
# Per (seed, N) it runs
#     scripts/review_feats.py          copy of the noisy folder with the top-N flagged rows corrected
#     coco-inc                         the memory learns the 4 tasks from the copy (no screen)
#     scripts/cil_baselines.py         table saved to OUT_DIR/review_<kind>_p<rate>_n<N>_s<seed>.txt, plus review_..._.json
# The copy is deleted afterwards. Runs whose .txt exists are skipped.
# Settings (environment):
#     KIND=nearest  RATE=20  SEEDS="0 1 2"  NS="1000 2500 5000 10000 100000000"   (the last N reviews every flagged row)
#     PY=.venv/bin/python  DRY=1 prints the commands only
# Summarise with: python experiments/summarize_review_local.py OUT_DIR --base NOISY_ROOT_PARENT --out review_local.md
set -euo pipefail
cd "$(dirname "$0")/.."
CLEAN=${1:?clean feature folder}
ROOT=${2:?folder with the noisy copies}
OUT=${3:?output folder}
KIND=${KIND:-nearest}
RATE=${RATE:-20}
SEEDS=${SEEDS:-"0 1 2"}
NS=${NS:-"1000 2500 5000 10000 100000000"}
PY=${PY:-.venv/bin/python}
DRY=${DRY:-0}

# Keep feature paths literal, including spaces and quotes.
run() {
    if [ "$DRY" = 1 ]; then
        printf '%q ' "$@"
        echo
    else "$@"; fi
}

# Delete only this invocation's temporary copies, including on a failed run.
if [ "$DRY" = 1 ]; then
    dst="$OUT/preview"
else
    mkdir -p "$OUT"
    work=$(mktemp -d "$OUT/.review.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    dst="$work/feats"
fi
for s in $SEEDS; do
    for n in $NS; do
        name=review_${KIND}_p${RATE}_n${n}_s${s}
        if [ -s "$OUT/$name.txt" ] && [ -s "$OUT/$name.json" ]; then
            echo "skip $name (done)"
            continue
        fi
        run "$PY" scripts/review_feats.py "$CLEAN" "$ROOT/${KIND}_p${RATE}_s${s}" "$dst" --top "$n"
        run env KF_FEATS="$dst" cargo run --release --locked --offline --manifest-path local_coco/Cargo.toml --
        if [ "$DRY" = 1 ]; then
            run env COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py
        else
            COCO_FEATS_OUT="$dst" "$PY" scripts/cil_baselines.py >"$work/table"
            mv "$dst/review.json" "$OUT/$name.json"
            mv "$work/table" "$OUT/$name.txt"
            rm -rf -- "$dst"
            echo "done $name"
        fi
    done
done
