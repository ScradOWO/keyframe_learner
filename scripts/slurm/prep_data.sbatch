#!/bin/bash
# Extract the downloaded archives into $KF_ROOT/data/raw and build the image index. Runs on a compute node.
#SBATCH --job-name=kf-prep
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/basak.r/keyframe/logs/prep_%j.log
set -e
source /scratch/basak.r/keyframe/code/scripts/slurm/common.sh
D=$KF_ROOT/data/downloads; R=$KF_ROOT/data/raw
mkdir -p $R/coco $R/VOCdevkit
cd $R/coco
[ -d annotations ] || unzip -q $D/annotations_trainval2017.zip
[ -d val2017 ] || unzip -q $D/val2017.zip
# train2017 is large: unzip only the images the split files name (the zip is checked against that list below).
if [ -f $D/train2017.zip ] && [ ! -f $R/coco/.train_done ]; then
  $PY - <<PYEOF
import os, sys, zipfile
sys.path.insert(0, "$KF_ROOT/code/pipeline")
import common as C
need = set()
for n in ("all_task_test","all_task_val","t2_train","t3_train","t4_train","t2_ft","t3_ft","t4_ft"):
    need |= {l.strip() for l in open(os.path.join(C.SPLITS, n + ".txt")) if len(l.strip()) == 12}
z = zipfile.ZipFile("$D/train2017.zip")
want = [m for m in z.namelist() if m.endswith(".jpg") and os.path.basename(m)[:-4] in need]
print("train2017 images to extract:", len(want), flush=True)
z.extractall("$R/coco", want)
open("$R/coco/.train_done", "w").write(str(len(want)))
PYEOF
fi
cd $R/VOCdevkit/..
for t in VOCtrainval_2007 VOCtest_2007 VOCtrainval_2012; do
  [ -f $R/.$t.done ] || { tar -xf $D/$t.tar -C $R --wildcards '*Annotations*' '*JPEGImages*' '*ImageSets/Main*' && touch $R/.$t.done; }
done
cd $KF_ROOT/code && $PY pipeline/build_index.py
