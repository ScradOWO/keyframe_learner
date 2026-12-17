"""Extend the local pilot to every ORE test image, keeping training and calibration fixed.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import json
import shutil
from pathlib import Path

from tqdm import tqdm

import build_index as index
import common as C
import extract
from local_pilot import PILOT, ROOT


def missing_test_ids(test, records, cached):
    """Require a disjoint pilot with exactly one cache entry per indexed test image."""
    pilot = {r["id"] for r in records if r["roles"] == ["test"]}
    other = {r["id"] for r in records if r["roles"] != ["test"]}
    if test & other or not pilot <= test or pilot != set(cached) or len(cached) != len(pilot):
        raise ValueError("Pilot roles or cached IDs disagree with the published test split")
    return sorted(test - pilot)


def prepare(root, *, read_only=False):
    """Build additional test records, or snapshot pending work without disturbing a live run."""
    if not root.exists():
        if read_only:
            raise FileNotFoundError(root)
        staging = root.with_suffix(".partial")
        shutil.copytree(PILOT, staging, dirs_exist_ok=True)
        staging.rename(root)
    q = root / "cache/q0_test"
    if not read_only:
        extract.check_config(str(q), 50)
    with (PILOT / "data/index/images.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    # Verify the pilot test IDs before assigning more shard numbers.
    original = sorted((PILOT / "cache/q0_test").glob("*.done"))
    cached = [i for marker in original for i in json.loads((q / marker.name).read_text())["ids"]]
    test = set(index.read_ids("all_task_test"))
    missing = missing_test_ids(test, records, cached)
    print(
        f"Test coverage: {len(cached):,} from pilot + {len(missing):,} additional = {len(test):,} unique images"
    )
    print("Preparing annotations and checking saved images ...")
    C.RAW = str(ROOT)
    info, gt = index.load_coco({i for i in missing if C.image_source(i) == "coco"}, splits=("val2017",))
    C.RAW = str(ROOT / "voc")
    out = root / "data/index"
    # Preserve every existing shard number during a resume.
    pending = []
    for k, i in enumerate(missing, start=len(original)):
        source = C.image_source(i)
        if source == "coco":
            file, w, h = info[i]
            boxes = gt.get(i, [])
        else:
            file, w, h, boxes, _ = index.voc_record(i)
            file = "voc/" + file
        if not (ROOT / file).is_file():
            raise FileNotFoundError(ROOT / file)
        xml = out / "eval/Annotations" / (i + ".xml")
        if not read_only and not xml.is_file():
            tmp = xml.with_suffix(".tmp")
            index.write_coco_xml(tmp, i, w, h, boxes)
            tmp.replace(xml)
        rec = dict(id=i, roles=["test"], source=source, file=file, w=w, h=h)
        records.append(rec)
        base = q / f"{k:06d}"
        if not completed(base, i):
            pending.append((base, dict(rec, gt=boxes)))
    C.RAW = str(ROOT)
    if read_only:
        return pending, len(missing)
    tmp = out / "images.jsonl.tmp"
    with tmp.open("w") as f:
        for rec in records:
            print(json.dumps(rec), file=f)
    tmp.replace(out / "images.jsonl")
    return pending, len(missing)


def completed(base, image_id):
    """Only trust a completed shard for this exact ID with all payloads present."""
    marker = base.with_suffix(".done")
    if not marker.exists():
        return False
    meta = json.loads(marker.read_text())
    if meta["ids"] != [image_id]:
        raise ValueError(f"Unexpected image in {marker}")
    for ext in (".rows.tsv", ".rle.jsonl", ".feat.f16"):
        file = base.with_suffix(ext)
        if not file.is_file() or (
            ext == ".feat.f16" and file.stat().st_size != meta["rows"] * C.FEAT_DIM * 2
        ):
            raise ValueError(f"Incomplete saved payload {file}")
    return True


def extend(pending, total):
    """Save each new image before advancing the progress bar."""
    print(
        f"Additional images already saved: {total - len(pending):,}/{total:,}. Remaining: {len(pending):,}."
    )
    if not pending:
        return
    import torch

    print(f"Loading SAM and DINOv2 offline on {torch.cuda.get_device_name(0)} ...")
    gen, dino = extract.load_models("cuda", False)
    with tqdm(
        total=total,
        initial=total - len(pending),
        desc="SAM + DINOv2",
        unit="img",
        bar_format="{l_bar}{bar:14}| {n_fmt}/{total_fmt}  {rate_fmt}  elapsed {elapsed}  ETA {remaining}{postfix}",
        smoothing=0.05,
        miniters=1,
    ) as bar:
        for base, rec in pending:
            rows, features, masks, mismatch, _, _ = extract.process_shard([rec], gen, dino, "cuda")
            if mismatch:
                raise ValueError(f"Image size differs from annotation: {rec['id']}")
            # The copied pilot keeps its original 50-image shards. Each new shard is one resumable image.
            extract.write_shard(str(base), rows, features, masks, {"ids": [rec["id"]], "rows": len(rows)})
            bar.set_postfix_str(f"{rec['source']} {rec['id']}", refresh=False)
            bar.update()
            if bar.n % 50 == 0 or bar.n == total:
                tqdm.write(str(bar))


if __name__ == "__main__":
    target = ROOT / "ore_full_test"
    if Path(C.KF_ROOT) != target:
        raise SystemExit("Use bash experiments/full_test.sh from the project root")
    extend(*prepare(target))
