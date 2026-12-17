"""Evaluate the ORE test set with pilot or full Explorer training on separate Modal volumes.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import json
import sys
import time
from pathlib import Path

import modal

app = modal.App("keyframe-ore-test")
volume = modal.Volume.from_name("keyframe-ore-test-v1")
data = Path("/data")
mount = {str(data): volume}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.23.0",
        "numpy==2.5.5",
        "pillow==13.0.0",
        "pycocotools==2.0.11",
        "tqdm",
    )
    .env(
        {
            "KF_ROOT": str(data),
            "HF_HUB_DISABLE_XET": "1",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONUNBUFFERED": "1",
        }
    )
)
if modal.is_local():
    root = Path(__file__).resolve().parents[1]
    for name in ("common.py", "extract.py", "colab_worker.py"):
        image = image.add_local_file(root / "pipeline" / name, "/work/pipeline/" + name)
    if (root / "results/modal/jobs.json").is_file():
        image = image.add_local_file(root / "results/modal/jobs.json", "/work/jobs.json")


def jobs():
    """Read the frozen local pending list with original shard numbers."""
    return json.loads(Path("/work/jobs.json").read_text())


@app.function(image=image, volumes=mount, cpu=2, memory=4096, timeout=900, scaledown_window=2)
def stage():
    """Verify public images and pin the two model revisions before reserving any GPU."""
    sys.path.insert(0, "/work/pipeline")
    from colab_worker import REVISIONS, images
    from huggingface_hub import snapshot_download

    for model, revision in REVISIONS.items():
        snapshot_download(
            model,
            revision=revision,
            local_dir=data / "weights" / model.split("/")[-1],
            allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
        )
    volume.commit()
    records = [r for _, r in jobs()]
    for source in sorted({r["source"] for r in records}):
        images(source, records)
        volume.commit()
        print("Ready", source, sum(r["source"] == source for r in records))


def batches():
    """Mix both sources deterministically and preserve batch identity across restarts."""
    import random

    records = jobs()
    random.Random(0).shuffle(records)
    return [records[i : i + 25] for i in range(0, len(records), 25)]


def part(batch):
    """Match the existing checkpoint writer's archive name."""
    return data / "parts" / f"keyframe-{batch[0][0]}-{batch[-1][0]}.zip"


@app.function(
    image=image,
    volumes=mount,
    gpu="H100",
    cpu=(2, 4),
    memory=(8192, 16384),
    max_containers=10,
    timeout=1500,
    retries=0,
    scaledown_window=2,
)
def extract_batches(worker: int = -1, deadline: int = 0):
    """Run the first checkpoint as a benchmark, or one disjoint slice of the remaining batches."""
    import shutil

    started = time.monotonic()
    sys.path.insert(0, "/work/pipeline")
    import extract
    import torch
    from colab_worker import checkpoint

    work = batches()
    if worker == -1:
        deadline = int(time.time()) + 160
        work = work[:1]
    elif 0 <= worker < 10 and time.time() < deadline:
        work = work[worker::10]
    else:
        raise ValueError("Invalid worker or expired time allowance")
    # Resume at complete batch boundaries.
    work = [b for b in work if not part(b).exists()]
    total = sum(map(len, work))
    if not total:
        return 0
    print(f"Worker {worker} | {torch.cuda.get_device_name()} | {total} images")
    folder = Path("/work/output")
    extract.check_config(str(folder), 50)
    (data / "parts").mkdir(exist_ok=True)
    gen, dino = extract.load_models("cuda", False)
    ready = time.monotonic()
    count = 0
    dino_time = 0.0
    for batch in work:
        if time.time() > deadline:
            raise TimeoutError("Reached the compute allowance. Completed checkpoints are saved.")
        for key, rec in batch:
            rows, features, masks, mismatch, _, timing = extract.process_shard([rec], gen, dino, "cuda")
            if mismatch:
                raise ValueError(f"Image size mismatch for {rec['id']}")
            extract.write_shard(
                str(folder / key), rows, features, masks, {"ids": [rec["id"]], "rows": len(rows)}
            )
            count += 1
            dino_time += timing
            if worker == -1 and count % 5 == 0:
                print(f"Sample {count}/{total} | {(time.monotonic() - ready) / count:.2f} s/image")
        # Publish only an atomic, complete archive to the shared volume.
        path = checkpoint(folder, [key for key, _ in batch])
        dest = part(batch)
        assert path.name == dest.name
        tmp = dest.with_suffix(".part")
        shutil.copyfile(path, tmp)
        tmp.replace(dest)
        volume.commit()
        rate = (time.monotonic() - ready) / count
        print(
            f"Worker {worker} | saved {count}/{total} | {rate:.2f} s/image | DINO {dino_time / count:.2f} s/image "
            f"| ETA {rate * (total - count) / 60:.1f} min | elapsed {time.monotonic() - started:.1f}s"
        )
    return count


@app.function(image=image, volumes=mount, timeout=2000, retries=0, scaledown_window=2)
def extend():
    """Run all missing batches remotely and verify the complete set of checkpoints."""
    work = batches()
    if not part(work[0]).is_file():
        raise RuntimeError("Benchmark extract_batches first and check the credit budget.")
    expected = {part(b) for b in work}
    if len(expected) != len(work):
        raise ValueError("Duplicate checkpoint paths")
    deadline = int(time.time()) + 1400
    print("New images saved", sum(extract_batches.starmap([(i, deadline) for i in range(10)])))
    volume.reload()
    if expected != set((data / "parts").glob("*.zip")):
        raise ValueError("Incomplete or unexpected checkpoints")
    print(f"Complete. {len(work)} checkpoints for {len(jobs())} images.")


# Full-test evaluation. Send only the existing runners, frozen split files and CPU memory binary.
eval_image = image
if modal.is_local():
    for name in (
        "baselines/data.py",
        "baselines/detect.py",
        "baselines/keyframe.py",
        "baselines/methods.py",
        "baselines/objectness.py",
        "baselines/rules.py",
        "baselines/run_baselines.py",
        "eval/bytes.py",
        "eval/runlog.py",
        "eval/owod_eval.py",
        "eval/ore_ref/pascal_voc_evaluation.py",
        "eval/splits/ore_m_owodb/all_task_test.txt",
        "eval/splits/ore_m_owodb/all_task_val.txt",
        "experiments/local_study.sh",
        "experiments/local_tables.py",
        "experiments/pick_config.py",
        "experiments/summarize.py",
        "memory/target/release/kfmem",
    ):
        eval_image = eval_image.add_local_file(root / name, "/work/" + name)

workdir = Path("/work")
explorer_volume = modal.Volume.from_name("keyframe-ore-explorer-v1")
explorer_mount = {str(data): explorer_volume}


def unpack_explorer(sha256):
    """Verify the uploaded evaluation subset before reusing it in this container."""
    import hashlib
    import shutil
    import zipfile

    target = workdir / "datasets/ore_explorer"
    ready = target / ".ready"
    if ready.exists():
        if ready.read_text() != sha256:
            raise ValueError("Unexpected Explorer snapshot")
        return
    archive = workdir / "cache.zip"
    shutil.copyfile(data / archive.name, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError("Explorer upload checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    ready.write_text(sha256)


def unpack_cache():
    """Reconstruct the same cache on ephemeral disk, checking each batch against the assignment."""
    import io
    import shutil
    import zipfile

    target = workdir / "datasets/ore_full_test"
    queue = target / "cache/q0_test"
    if (target / ".ready").exists():
        return
    shutil.copyfile(data / "prior.zip", workdir / "prior.zip")
    with zipfile.ZipFile(workdir / "prior.zip") as z:
        z.extractall(target)
    config = json.loads((queue / "config.json").read_text())
    for batch in batches():
        with zipfile.ZipFile(io.BytesIO(part(batch).read_bytes())) as z:
            if json.loads(z.read("config.json")) != config:
                raise ValueError(f"Different extraction settings in {part(batch)}")
            for key, rec in batch:
                if (queue / (key + ".done")).exists() or json.loads(z.read(key + ".done"))["ids"] != [
                    rec["id"]
                ]:
                    raise ValueError(f"Duplicate or mismatched image {key}")
                for suffix in (".feat.f16", ".rows.tsv", ".done"):
                    z.extract(key + suffix, queue)
    (target / ".ready").touch()


def run_one(name, seed, commit, sha256=None):
    """Run a single original job and make only completed result directories resumable."""
    import os
    import shutil
    import subprocess
    import zipfile

    storage = explorer_volume if sha256 else volume
    runs = workdir / "results" / ("explorer" if sha256 else "full_test")
    mode = "--explorer" if sha256 else "--full-test"
    dest = data / f"runs/{name}-{seed}.zip"
    if dest.is_file():
        print("Reusing", dest)
        return str(dest)
    print("Preparing", name, seed)
    if sha256:
        unpack_explorer(sha256)
    else:
        unpack_cache()
    # Match the paths expected by the local study runner.
    python = workdir / ".venv/bin/python"
    if not python.exists():
        python.parent.mkdir(parents=True, exist_ok=True)
        python.symlink_to(sys.executable)
    binary = workdir / "kfmem"
    if not binary.exists():
        shutil.copyfile(workdir / "memory/target/release/kfmem", binary)
        binary.chmod(0o755)
    if name == "linear_replay":
        storage.reload()
        with zipfile.ZipFile(data / f"runs/ref-{seed}.zip") as z:
            z.extractall(runs)
    subprocess.run(
        ["bash", "experiments/local_study.sh", name, str(seed), mode],
        cwd=workdir,
        check=True,
        env=dict(
            os.environ, KF_GIT_COMMIT=commit, KF_MEM_BIN=str(binary), KFMEM_THREADS="6" if sha256 else "4"
        ),
    )
    # Do not reuse an archive if the evaluator stopped early.
    (folder,) = runs.glob(f"*_{name}_s{seed}")
    if "done in " not in (folder / "run.log").read_text():
        raise RuntimeError(f"Incomplete run in {folder}")
    archive = shutil.make_archive(str(workdir / f"{name}-{seed}"), "zip", runs, folder.name)
    tmp = dest.with_suffix(".part")
    shutil.copyfile(archive, tmp)
    tmp.replace(dest)
    storage.commit()
    return str(dest)


# Torch uses a GPU for 1-NN and linear heads. All keyframe learning and scoring stays in Rust on CPU.
resources = dict(
    image=eval_image,
    volumes=mount,
    cpu=(3, 4),
    memory=(12288, 24576),
    timeout=2400,
    retries=0,
    scaledown_window=2,
)


@app.function(**resources, max_containers=8)
def cpu_job(name, seed, commit):
    """Evaluate either memory configuration or the two statistical baselines."""
    return run_one(name, seed, commit)


@app.function(**resources, gpu="T4", max_containers=10)
def torch_job(name, seed, commit):
    """Run nearest neighbour or linear classification on the common features."""
    return run_one(name, seed, commit)


@app.function(image=eval_image, volumes=mount, memory=1024, timeout=6500, retries=0, scaledown_window=2)
def evaluate(commit: str):
    """Run independent methods concurrently. Only replay needs its paired reference first."""
    if len(commit) != 40 or not all(c in "0123456789abcdef" for c in commit):
        raise ValueError("Pass the full source commit hash")
    expected = {part(b) for b in batches()}
    deadline = time.monotonic() + 1500
    while True:
        saved = set((data / "parts").glob("*.zip"))
        if saved == expected:
            break
        if saved - expected or time.monotonic() > deadline:
            raise ValueError("Unexpected or missing checkpoints. Check extraction logs before resuming.")
        print(f"Waiting for extraction | {len(saved)}/{len(expected)} checkpoints")
        time.sleep(30)
        volume.reload()
    run_study(commit)


# The full training queues require more RAM during the T1 object-space fit.
explorer_resources = dict(resources, volumes=explorer_mount, cpu=(4, 6), memory=(16384, 32768), timeout=3000)


@app.function(**explorer_resources, max_containers=6)
def explorer_memory(name, seed, commit, sha256):
    """Fit and score one Rust memory on the complete training split."""
    return run_one(name, seed, commit, sha256)


@app.function(**explorer_resources, gpu="T4", max_containers=3)
def explorer_replay(name, seed, commit, sha256):
    """Match the reference memory budget for the same seed and task."""
    return run_one(name, seed, commit, sha256)


@app.function(
    image=eval_image, volumes=explorer_mount, memory=2048, timeout=6500, retries=0, scaledown_window=2
)
def explorer(commit: str, sha256: str):
    """Pin the cache and source so a resumed run cannot mix different studies."""
    import re

    if not re.fullmatch("[0-9a-f]{40}", commit) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Pass the source commit and Explorer archive SHA-256")
    if not (data / "cache.zip").is_file():
        raise FileNotFoundError("Upload cache.zip to the Explorer volume first")
    manifest = data / "snapshot.json"
    snapshot = dict(commit=commit, sha256=sha256)
    if manifest.exists():
        if json.loads(manifest.read_text()) != snapshot:
            raise ValueError("Different source or cache on the Explorer volume")
    else:
        manifest.write_text(json.dumps(snapshot))
    run_study(commit, sha256)


def run_study(commit, sha256=None):
    """Run independent methods concurrently, then audit and publish completed archives."""
    import shutil
    import subprocess
    import zipfile

    storage = explorer_volume if sha256 else volume
    cpu, gpu = (explorer_memory, explorer_replay) if sha256 else (cpu_job, torch_job)
    args = (commit, sha256) if sha256 else (commit,)
    study = "explorer" if sha256 else "full_test"
    runs = workdir / "results" / study
    (data / "runs").mkdir(exist_ok=True)
    storage.commit()
    refs = [cpu.spawn("ref", s, *args) for s in range(3)]
    others = [cpu.spawn("fullwidth", s, *args) for s in range(3)]
    if not sha256:
        others += [cpu_job.spawn(name, 0, commit) for name in ("ncm", "slda")]
        others.append(torch_job.spawn("knn", 0, commit))
        others += [
            torch_job.spawn(name, s, commit) for name in ("linear_joint", "linear_ft") for s in range(3)
        ]
    archives = []
    for seed, ref in enumerate(refs):
        archives.append(ref.get())
        others.append(gpu.spawn("linear_replay", seed, *args))
    archives.extend(call.get() for call in others)
    storage.reload()
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            z.extractall(runs)
    if sha256:
        shutil.copyfile(data / "snapshot.json", runs / "snapshot.json")
    mode = "--explorer" if sha256 else "--full-test"
    subprocess.run([sys.executable, "experiments/local_tables.py", str(runs), mode], cwd=workdir, check=True)
    archive = shutil.make_archive(str(workdir / study), "zip", runs)
    tmp = data / f"{study}.part"
    shutil.copyfile(archive, tmp)
    tmp.replace(data / f"{study}.zip")
    storage.commit()
    print(f"Audited results saved to {study}.zip")
