#!/bin/bash
# One-time setup in a teammate's own data root ($KF_ROOT): Python environment, model weights, and the COCO photos of the
# shards in $KF_ROOT/shards.txt. Submitted by run_extraction.sh; safe to rerun, since each step skips what is already there.
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
#SBATCH --job-name=kfb-setup
#SBATCH --partition=courses
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -e
: "${KF_ROOT:?run through run_extraction.sh}"
cd "$KF_ROOT"
module load python/3.13.5

# 1. Python environment with the exact versions that made the shared cache
if ! env/venv/bin/python -c "import torch, torchvision, transformers, pycocotools, PIL" 2>/dev/null; then
    echo "creating env/venv"
    rm -rf env/venv
    python3 -m venv env/venv
    env/venv/bin/pip install --quiet --upgrade pip
    env/venv/bin/pip install --quiet -r code/scripts/teammates/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu126
fi
env/venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

# 2. SAM ViT-B and DINOv2 ViT-B/14 weights into $KF_ROOT/weights
HF_HOME=$KF_ROOT/hf env/venv/bin/python code/pipeline/download_weights.py

# 3. Photos from the official COCO image server, skipping ones already downloaded. Each file is written under a temporary
#    name and renamed when complete, so a killed download never leaves a truncated photo behind.
cd data/raw
grep -v "^coco/train2017/" ../../images.txt && { echo "images.txt lists non-COCO-train files"; exit 1; }
mkdir -p coco/train2017
missing=${TMPDIR:-/tmp}/missing_$SLURM_JOB_ID.txt
while read -r p; do [ -s "$p" ] || echo "$p"; done < ../../images.txt > "$missing"
echo "photos to download: $(wc -l < "$missing") of $(wc -l < ../../images.txt)"
xargs -P 16 -I{} sh -c 'curl -sSf --retry 5 --retry-delay 3 -o "{}.part" "http://images.cocodataset.org/train2017/$(basename "{}")" && mv "{}.part" "{}"' < "$missing" || true
rm -f "$missing" coco/train2017/*.part

# 4. Check every photo opens; the extraction jobs start only if this job succeeds
cd "$KF_ROOT"
env/venv/bin/python - <<'EOF'
from PIL import Image
paths = [l.strip() for l in open("images.txt") if l.strip()]
bad = []
for p in paths:
    try:
        with Image.open("data/raw/" + p) as im:
            im.verify()
    except Exception:
        bad.append(p)
print(f"{len(paths) - len(bad)} of {len(paths)} photos OK")
if bad:
    print("missing or broken:", bad[:10])
    raise SystemExit("setup incomplete: rerun run_extraction.sh to fetch the rest")
EOF
echo "setup done"
