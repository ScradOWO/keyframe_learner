"""Pick the unfinished shards of some extraction workers and split them between teammates.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-27
CS 7170 Advanced Perception

    python3 select_shards.py --queue q3_coco --from-workers 0,3 --of 4 --names atharva,darshan --out DIR

Runs on Explorer with the system python3 (standard library only, streams images.jsonl). For each name it writes
DIR/<name>/shards.txt (shard numbers), images.jsonl (index records of those shards' images only) and images.txt (their
file paths under data/raw), which make_bundle.sh packs into that teammate's bundle.
"""
import argparse
import json
import os

KF_ROOT = os.environ.get("KF_ROOT", "/scratch/basak.r/keyframe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="q3_coco")
    ap.add_argument("--from-workers", required=True, help="comma-separated worker numbers whose shards are handed over")
    ap.add_argument("--of", type=int, required=True, help="worker count of the original split")
    ap.add_argument("--names", required=True, help="comma-separated teammate names, one bundle each")
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="hand out at most this many shards in total (for a test run)")
    ap.add_argument("--weights", default=None,
                    help="comma-separated relative shares, one per name (default equal), e.g. 480,280,280 when one person starts early")
    a = ap.parse_args()

    # unfinished shards of the handed-over workers, in order
    with open(os.path.join(KF_ROOT, "data", "index", "queues", a.queue + ".txt")) as f:
        ids = [l.strip() for l in f if l.strip()]
    shards = [ids[i:i + a.shard_size] for i in range(0, len(ids), a.shard_size)]
    qdir = os.path.join(KF_ROOT, "cache", a.queue)
    workers = {int(w) for w in a.from_workers.split(",")}
    todo = [k for k in range(len(shards)) if k % a.of in workers and not os.path.exists(os.path.join(qdir, f"{k:06d}.done"))]

    todo = todo[:a.limit] if a.limit else todo
    # deal them out one at a time to whoever is furthest below their share, so each list spreads over the whole queue
    names = a.names.split(",")
    weights = [float(w) for w in a.weights.split(",")] if a.weights else [1.0] * len(names)
    assert len(weights) == len(names), "one weight per name"
    share = {n: [] for n in names}
    for k in todo:
        n = min(names, key=lambda m: (len(share[m]) + 1) / weights[names.index(m)])
        share[n].append(k)
    want = {}
    for n, ks in share.items():
        for k in ks:
            for iid in shards[k]:
                want[iid] = n

    # index records and image paths of each teammate's images
    os.makedirs(a.out, exist_ok=True)
    files = {n: open(os.path.join(a.out, n + ".images.jsonl"), "w") for n in names}
    paths = {n: [] for n in names}
    with open(os.path.join(KF_ROOT, "data", "index", "images.jsonl")) as f:
        for line in f:
            iid = line[8:line.index('"', 8)]  # records start with {"id": "<id>"
            n = want.get(iid)
            if n:
                files[n].write(line)
                paths[n].append(json.loads(line)["file"])
    for n in names:
        files[n].close()
        d = os.path.join(a.out, n)
        os.makedirs(d, exist_ok=True)
        os.replace(os.path.join(a.out, n + ".images.jsonl"), os.path.join(d, "images.jsonl"))
        with open(os.path.join(d, "shards.txt"), "w") as f:
            f.write("".join(f"{k}\n" for k in share[n]))
        with open(os.path.join(d, "images.txt"), "w") as f:
            f.write("".join(p + "\n" for p in paths[n]))
        n_img = sum(len(shards[k]) for k in share[n])
        assert len(paths[n]) == n_img, f"{n}: {len(paths[n])} index records for {n_img} images"
        print(f"{n}: {len(share[n])} shards, {n_img} images")


if __name__ == "__main__":
    main()
