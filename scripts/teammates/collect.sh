#!/bin/bash
# Copies finished shards from teammates' scratch folders into the shared cache. Run from the Mac (it works over ssh):
#     bash scripts/teammates/collect.sh [user-or-path ...]   # default: keskar.at kedari.d
# A shard is copied only if it has its .done marker and is not in the shared cache yet; the data files go first and the
# .done marker last, so a half-copied shard never looks finished. Each copied shard is checked: feature rows must match
# the rows file. Nothing in the teammates' folders is changed.
# Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-27. CS 7170 Advanced Perception.
USERS=${*:-keskar.at kedari.d}
ssh -o ConnectTimeout=20 explorer bash -s -- $USERS <<'EOF'
dst=/scratch/basak.r/keyframe/cache/q3_coco
for u in "$@"; do
    src=/scratch/$u/keyframe/cache/q3_coco
    case "$u" in /*) src=$u/cache/q3_coco;; esac   # a data root given as a path (test runs)
    if [ ! -r "$src" ]; then echo "$u: cannot read $src yet (bundle not started, or access not granted)"; continue; fi
    new=0; bad=0; have=0
    for d in "$src"/*.done; do
        [ -e "$d" ] || break
        k=$(basename "$d" .done)
        if [ -e "$dst/$k.done" ]; then have=$((have + 1)); continue; fi
        rows=$(grep -c . "$src/$k.rows.tsv")
        bytes=$(stat -c %s "$src/$k.feat.f16")
        if [ "$bytes" -ne $((rows * 768 * 2)) ]; then echo "$u: shard $k has $rows rows but $bytes feature bytes, skipped"; bad=$((bad + 1)); continue; fi
        cp "$src/$k.rows.tsv" "$src/$k.feat.f16" "$src/$k.rle.jsonl" "$dst/" && cp "$d" "$dst/" && new=$((new + 1))
    done
    echo "$u: copied $new new shards ($have already in the shared cache, $bad skipped)"
done
echo "shared cache: $(ls $dst | grep -c '\.done$') of 1910 shards done"
EOF
