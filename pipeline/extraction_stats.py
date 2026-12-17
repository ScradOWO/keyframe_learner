"""Extraction progress and timing per queue and GPU type, from the shards' .done files.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

    python pipeline/extraction_stats.py [--name extraction_stats]

Writes results/<run_id>/extraction.csv (progress per queue) and timing.csv (seconds per image per queue, GPU and host).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
import common as C  # noqa: E402
import runlog  # noqa: E402

QUEUES = ["q0_test", "q1_val", "q2_t1", "q3_coco"]


def main():
    """Summarize the coverage and timing of completed shards."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="extraction_stats")
    ap.add_argument("--shard-size", type=int, default=50)
    a = ap.parse_args()
    run_dir = runlog.start_run(a.name, vars(a), 0)

    # Count expected images from each queue and completed images from its shard markers.
    progress, timing = (
        [],
        defaultdict(
            lambda: {"shards": 0, "images": 0, "sec": 0.0, "sec_sam": 0.0, "sec_dino": 0.0, "proposals": 0}
        ),
    )
    for q in QUEUES:
        with open(os.path.join(C.INDEX, "queues", q + ".txt")) as f:
            n_img = sum(1 for l in f if l.strip())
        n_shards = -(-n_img // a.shard_size)
        qdir = os.path.join(C.CACHE, q)
        done = sorted(f for f in os.listdir(qdir) if f.endswith(".done")) if os.path.isdir(qdir) else []
        img_done = 0
        for f in done:
            with open(os.path.join(qdir, f)) as fh:
                info = json.load(fh)
            img_done += info["images"]
            # Keep timing totals separate for each queue, GPU type and host.
            t = timing[(q, info.get("gpu", "?"), info.get("host", "?"))]
            t["shards"] += 1
            t["images"] += info["images"]
            t["proposals"] += info["proposals"]
            for k in ("sec", "sec_sam", "sec_dino"):
                t[k] += info[k]
        progress.append(
            {
                "queue": q,
                "images": n_img,
                "shards": n_shards,
                "shards_done": len(done),
                "images_done": img_done,
                "pct_done": round(100 * img_done / n_img, 1),
            }
        )
        print(progress[-1], flush=True)

    # Divide totals by image count so a partial shard carries the right weight.
    rows = [
        {
            "queue": q,
            "gpu": g,
            "host": h,
            "shards": t["shards"],
            "images": t["images"],
            "sec_per_image": t["sec"] / t["images"],
            "sam_sec_per_image": t["sec_sam"] / t["images"],
            "dino_sec_per_image": t["sec_dino"] / t["images"],
            "proposals_per_image": t["proposals"] / t["images"],
        }
        for (q, g, h), t in sorted(timing.items())
    ]
    runlog.write_metrics(run_dir, progress, "extraction.csv")
    runlog.write_metrics(run_dir, rows, "timing.csv")
    print(f"written to {run_dir}")


if __name__ == "__main__":
    main()
