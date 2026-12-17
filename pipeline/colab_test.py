"""Build a self-contained Colab notebook or import its completed batches locally.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import argparse
import base64
import fcntl
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np

from colab_worker import PARTS
from extend_test import ROOT, completed, prepare

TARGET = ROOT / "ore_full_test"
QUEUE = TARGET / "cache/q0_test"
OUT = ROOT.parent / "results/colab"

SETUP = """# Check the GPU and install only inside the Colab project.
import os, sys, subprocess, json, base64, gzip
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > T4 GPU, then reconnect.")
print(torch.cuda.get_device_name(0))
root = Path("/content/keyframe")
root.mkdir(exist_ok=True)
os.chdir(root)
for key, dest in {"KF_ROOT": ".", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache",
                  "HF_HOME": "cache/hf", "CUDA_CACHE_PATH": "cache/cuda"}.items():
    (root / dest).mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(root / dest)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
py = str(root / "env/bin/python")
if not Path(py).exists():
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", "env"], check=True)
subprocess.run([py, "-m", "pip", "install", "-q", "transformers==5.23.0", "pycocotools==2.0.11",
                "pillow==13.0.0", "tqdm"], check=True)
print("Environment ready")"""

RUN = """# Keep this tab open. Allow multiple downloads when prompted.
from google.colab import files
from tqdm.auto import tqdm
total = len(json.loads(Path("jobs.json").read_text()))
with tqdm(total=total, desc="SAM + DINOv2", unit="img") as progress, subprocess.Popen(
        [py, "-u", "colab_worker.py"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as worker:
    try:
        for line in worker.stdout:
            if line.startswith("PROGRESS "):
                progress.update(int(line.split()[1]))
            elif line.startswith("DOWNLOAD "):
                name = line.split(maxsplit=1)[1].strip()
                print("Save", name)
                files.download(name)
            else:
                print(line, end="")
        if worker.wait():
            raise RuntimeError("Extraction stopped. See the error above. Rerun this cell to resume in this runtime.")
    except BaseException:
        if worker.poll() is None:
            worker.terminate()
        raise
print("Done. Check the Downloads list against the ZIPs in the Colab output folder.")
print(*sorted(p.name for p in Path("output").glob("*.zip")), sep="\\n")"""


def notebook(jobs):
    """Bundle only extraction source and public test records, without paths to user files."""
    payload = base64.b64encode(gzip.compress(json.dumps(jobs).encode(), mtime=0)).decode()
    stage = "#@title Prepare the public test IDs and extractor\n"
    for file in ("common.py", "extract.py", "colab_worker.py"):
        stage += f"Path({file!r}).write_text({Path(__file__).with_name(file).read_text()!r})\n"
    stage += f"Path('jobs.json').write_bytes(gzip.decompress(base64.b64decode({payload!r})))\n"
    stage += f"print('Ready for {len(jobs):,} images in {(len(jobs) + 249) // 250} ZIPs')"
    intro = f"""# Keyframe detection · T4 extraction
Atharva Keskar, Romit Basak, Darshan Kedari · CS 7170 Advanced Perception · 13 December 2026

Select **Python 3 / T4 GPU / Latest**, then **Runtime → Run all**. This snapshot has **{len(jobs):,} pending test images**.
Keep the tab open and allow multiple downloads. Each 250-image ZIP is an independent checkpoint. The last may be shorter.

The notebook fetches public VOC and COCO images and frozen model weights. It does not mount Drive.
If a download is blocked, use the Files pane under `/content/keyframe/output` to download the finished ZIPs before disconnecting.
In the same runtime, rerun the last cell to resume. After a runtime reset, import saved ZIPs locally and regenerate this notebook.
Training and evaluation stay on your laptop."""
    cells = [dict(cell_type="markdown", metadata={}, source=intro)]
    for source in (SETUP, stage, RUN):
        compile(source, "<colab>", "exec")
        cells.append(dict(cell_type="code", metadata={}, source=source, execution_count=None, outputs=[]))
    return dict(
        nbformat=4,
        nbformat_minor=0,
        cells=cells,
        metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3")),
    )


def install(z, base, rec):
    """Validate one cache entry and publish only fixed local paths, with the completion marker last."""
    blobs = {}
    for ext in PARTS:
        item = z.getinfo(base.name + ext)
        if item.file_size > 32 * 1024**2:
            raise ValueError(f"Oversize entry {item.filename}")
        blobs[ext] = z.read(item)
    meta = json.loads(blobs[".done"])
    masks = json.loads(blobs[".rle.jsonl"])
    rows = [line.split("\t") for line in blobs[".rows.tsv"].decode().splitlines()]
    x = np.frombuffer(blobs[".feat.f16"], dtype="<f2").reshape(-1, 768)
    if (
        meta["ids"] != [rec["id"]]
        or meta["rows"] != len(rows)
        or len(x) != len(rows)
        or not np.isfinite(x).all()
        or any(masks[k] != rec[k] for k in ("id", "h", "w"))
        or len(rows) != len(masks["rle"]) + len(rec["gt"])
    ):
        raise ValueError(f"Invalid cache entry {base.name}")
    for j, r in enumerate(rows):
        if len(r) != 11 or r[0] != rec["id"]:
            raise ValueError(f"Bad row for {base.name}")
        if j < len(masks["rle"]):
            if (
                r[1:4] != ["P", "-1", "0"]
                or int(r[10]) != j
                or not np.isfinite(np.array(r[4:10], float)).all()
            ):
                raise ValueError(f"Bad proposal for {base.name}")
        else:
            gt = rec["gt"][j - len(masks["rle"])]
            if r[1:4] != ["G", str(gt["cls"]), str(gt["difficult"])] or not np.allclose(
                np.array(r[4:8], float), gt["box"], rtol=0, atol=0.00501
            ):
                raise ValueError(f"Bad ground truth for {base.name}")
    if completed(base, rec["id"]):
        return False
    for ext, data in blobs.items():
        dest = base.with_suffix(ext)
        tmp = base.with_suffix(ext + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return True


def merge(pending, folder=OUT):
    """Reject concurrent local extraction and never overwrite an already completed image."""
    archives = sorted(folder.glob("keyframe-*.zip"))
    if not archives:
        raise SystemExit(f"Save the downloaded keyframe-*.zip files in {folder} first")
    config = json.loads((QUEUE / "config.json").read_text())
    remaining = {base.name: (base, rec) for base, rec in pending}
    for path in archives:
        with zipfile.ZipFile(path) as z:
            if json.loads(z.read("config.json")) != config:
                raise ValueError(f"Settings differ from local extraction in {path}")
            keys = [name[:-5] for name in z.namelist() if name.endswith(".done")]
            if not keys or len(keys) > 250 or any(len(k) != 6 or not k.isdecimal() for k in keys):
                raise ValueError(f"Invalid batch {path}")
            added = 0
            for key in keys:
                if key in remaining:
                    added += install(z, *remaining.pop(key))
            print(f"{path.name}: imported {added}, skipped {len(keys) - added}")
    print(f"{len(remaining):,} test images remaining.")


def main():
    """Snapshot the exact pending assignment or import batches and refresh the notebook."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["make", "merge"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT.parent / "results/full_test/lock").open("a") as lock:
        if args.action == "merge":
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Stop the local full-test runner with Ctrl+C before merging.")
        pending, _ = prepare(TARGET, read_only=True)
        if args.action == "merge":
            merge(pending)
            pending, _ = prepare(TARGET, read_only=True)
        if pending:
            path = OUT / "Keyframe_T4.ipynb"
            path.write_text(json.dumps(notebook([(b.name, r) for b, r in reversed(pending)])))
            print(f"{len(pending):,} images left. Upload {path} to Colab to continue there.")
        else:
            print("Extraction complete. Run bash experiments/full_test.sh locally to evaluate.")


if __name__ == "__main__":
    main()
