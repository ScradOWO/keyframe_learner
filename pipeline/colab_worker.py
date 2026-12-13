"""Extract the pending ORE test images in a temporary Colab project, with browser checkpoints.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import common as C
import extract

ARCHIVES = {
    "voc07": ("VOCtest_06-Nov-2007.tar", "6836888e2e01dca84577a849d339fa4f73e1e4f135d312430c4856b5609b4892",
              ["https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/", "https://data.pjreddie.com/files/"]),
    "coco": ("val2017.zip", "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
             ["https://s3.amazonaws.com/images.cocodataset.org/zips/", "https://images.cocodataset.org/zips/"]),
}
REVISIONS = {"facebook/sam-vit-base": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
             "facebook/dinov2-base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}
PARTS = (".rows.tsv", ".feat.f16", ".rle.jsonl", ".done")


def images(source, records):
    """Fetch the original archive and copy only named JPEGs to the project."""
    name, digest, mirrors = ARCHIVES[source]
    archive = Path(name)
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        for mirror in mirrors:
            try:
                print("Fetching", mirror + name)
                with urlopen(mirror + name, timeout=90) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError("Archive checksum mismatch")
                tmp.replace(archive)
                break
            except (OSError, ValueError) as err:
                print(err)
        else:
            raise RuntimeError(f"Could not fetch verified {name}")
    with (zipfile.ZipFile(archive) if source == "coco" else tarfile.open(archive)) as pack:
        for rec in records:
            if rec["source"] != source:
                continue
            dest = Path(C.RAW) / rec["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            key = rec["file"].split("/", 1)[1]
            with (pack.open(key) if source == "coco" else pack.extractfile(key)) as f:
                dest.write_bytes(f.read())


def checkpoint(folder, keys):
    """Pack a batch only once all four payloads exist for every image."""
    path = folder / f"keyframe-{keys[0]}-{keys[-1]}.zip"
    with zipfile.ZipFile(path.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(folder / "config.json", "config.json")
        for key in keys:
            for suffix in PARTS:
                z.write(folder / (key + suffix), key + suffix)
    path.with_suffix(".part").replace(path)
    return path


def main():
    """Work from the end of the test list and emit a download after every batch."""
    import torch
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available():
        raise RuntimeError("Select a T4 GPU in Colab and reconnect")
    print("Using", torch.cuda.get_device_name(0))
    jobs = json.loads(Path("jobs.json").read_text())
    folder = Path("output")
    extract.check_config(str(folder), 50)
    for model, revision in REVISIONS.items():
        snapshot_download(model, revision=revision, local_dir=Path(C.WEIGHTS) / model.split("/")[-1],
                          allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
    gen, dino = extract.load_models("cuda", False)
    loaded = set()
    for start in range(0, len(jobs), 250):
        batch = jobs[start:start + 250]
        path = folder / f"keyframe-{batch[0][0]}-{batch[-1][0]}.zip"
        if path.exists():
            print(f"Already saved in this runtime: {path}")
            print("PROGRESS", len(batch))
            continue
        for key, rec in batch:
            base = folder / key
            if not base.with_suffix(".done").exists():
                if rec["source"] not in loaded:
                    images(rec["source"], (r for _, r in jobs))
                    loaded.add(rec["source"])
                rows, features, masks, mismatch, _, _ = extract.process_shard([rec], gen, dino, "cuda")
                if mismatch:
                    raise ValueError(f"Image size mismatch for {rec['id']}")
                extract.write_shard(str(base), rows, features, masks, {"ids": [rec["id"]], "rows": len(rows)})
            print("PROGRESS", 1)
        print("DOWNLOAD", checkpoint(folder, [key for key, _ in batch]))


if __name__ == "__main__":
    main()
