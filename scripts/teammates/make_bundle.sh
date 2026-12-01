#!/bin/bash
# Builds one extraction bundle per teammate from the unfinished shards of some COCO workers. Run from the repo root on the
# Mac after syncing the code to Explorer:
#     bash scripts/teammates/make_bundle.sh                 # defaults: workers 0,3 of 4, split between atharva and darshan
#     FROM=0,1,2,3 NAMES=romit,atharva,darshan WEIGHTS=480,280,280 bash scripts/teammates/make_bundle.sh
# The name in SELF (default romit) gets no bundle: its list is saved as $R/lists/<name>_shards.txt for your own jobs.
# Writes handoff/kf_bundle_<name>.tar.gz (gitignored). Cancel your own jobs for those workers first, or both sides will
# process the same shards. The bundle holds the code, the index records of that teammate's images only, the queue file,
# the cache config and the scripts; photos, weights and the environment are fetched by the setup job on their side.
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
set -e
FROM=${FROM:-0,3}
NAMES=${NAMES:-atharva,darshan}
R=/scratch/basak.r/keyframe
TMP=$R/handoff_tmp
mkdir -p handoff

ssh -o ConnectTimeout=20 explorer "cd $R/code && python3 scripts/teammates/select_shards.py --from-workers $FROM --of 4 --names $NAMES --out $TMP ${LIMIT:+--limit $LIMIT} ${WEIGHTS:+--weights $WEIGHTS}"
for n in ${NAMES//,/ }; do
    if [ "$n" = "${SELF:-romit}" ]; then
        # your own share runs straight into the shared cache: keep just its shard list on the cluster
        ssh -o ConnectTimeout=20 explorer "mkdir -p $R/lists && cp $TMP/$n/shards.txt $R/lists/${n}_shards.txt"
        echo "$R/lists/${n}_shards.txt (run on your own GPUs)"
        continue
    fi
    stage=$(mktemp -d)
    k=$stage/keyframe
    mkdir -p "$k/code" "$k/data/index/queues" "$k/cache/q3_coco"
    # only the study folders: the repo root also holds datasets/, fonts/ and build output
    rsync -a --exclude target --exclude __pycache__ --exclude .DS_Store \
          baselines eval experiments memory pipeline scripts "$k/code/"
    scp -q "explorer:$TMP/$n/shards.txt" "explorer:$TMP/$n/images.txt" "$k/"
    scp -q "explorer:$TMP/$n/images.jsonl" "$k/data/index/"
    scp -q "explorer:$R/data/index/queues/q3_coco.txt" "$k/data/index/queues/"
    scp -q "explorer:$R/cache/q3_coco/config.json" "$k/cache/q3_coco/"
    cp scripts/teammates/run_extraction.sh scripts/teammates/status.sh scripts/teammates/INSTRUCTIONS.txt "$k/"
    COPYFILE_DISABLE=1 tar --no-xattrs -czf "handoff/kf_bundle_$n.tar.gz" -C "$stage" keyframe   # no macOS metadata files
    rm -rf "$stage"
    echo "handoff/kf_bundle_$n.tar.gz ($(du -h "handoff/kf_bundle_$n.tar.gz" | cut -f1))"
done
ssh -o ConnectTimeout=20 explorer "rm -rf $TMP"
