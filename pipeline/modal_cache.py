"""Snapshot the pilot and import only validated Modal checkpoints, under the local full-test lock.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import argparse
import fcntl
import json
import zipfile

from colab_test import PARTS, TARGET, merge
from extend_test import ROOT, prepare

OUT = ROOT.parent / "results/modal"


def snapshot(pending):
    """Keep one immutable assignment for the volume, including the original local cache."""
    manifest, prior = OUT / "jobs.json", OUT / "prior.zip"
    if not pending or manifest.exists() or prior.exists():
        raise SystemExit("No pending work or snapshot already exists. Reuse the existing snapshot to resume.")
    index = TARGET / "data/index"
    files = [index / "images.jsonl", *sorted((index / "eval/Annotations").glob("*.xml"))]
    for name in ("q0_test", "q1_val", "q2_t1", "q3_coco"):
        queue = TARGET / "cache" / name
        files.append(queue / "config.json")
        for marker in sorted(queue.glob("*.done")):
            files.extend(marker.with_suffix(suffix) for suffix in PARTS)
    with zipfile.ZipFile(prior.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:
            if not p.is_file() or p.resolve() != p:
                raise ValueError(f"Missing or linked cache file {p}")
            z.write(p, p.relative_to(TARGET))
    manifest.with_suffix(".part").write_text(json.dumps([(p.name, r) for p, r in pending]))
    prior.with_suffix(".part").replace(prior)
    manifest.with_suffix(".part").replace(manifest)
    print(f"Snapshot ready for {len(pending):,} images in {OUT}")


def main():
    """Exclude the local GPU runner and any concurrent import."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["snapshot", "merge"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = ROOT.parent / "results/full_test/lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending, _ = prepare(TARGET, read_only=True)
        if args.action == "snapshot":
            snapshot(pending)
        elif pending:
            merge(pending, OUT / "parts")
            missing, _ = prepare(TARGET, read_only=True)
            if missing:
                raise SystemExit(f"Still missing {len(missing)} images")
        else:
            print("All test images are already cached.")


if __name__ == "__main__":
    main()
