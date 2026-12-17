"""Pack the Explorer features used by the fixed-alpha, keep-all evaluation.
Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-13. CS 7170 Advanced Perception.
"""

import hashlib
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/ore_explorer"
OUTPUT = ROOT / "results/modal_explorer/cache.zip"


def pack():
    """Keep every test and T1 row, and paired ground-truth rows for calibration and T2–4."""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".part")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with zipfile.ZipFile(tmp, "x") as out:
        for queue, count in (("q0_test", 183), ("q1_val", 80), ("q2_t1", 312), ("q3_coco", 1910)):
            folder = SOURCE / "cache" / queue
            out.write(folder / "config.json", f"cache/{queue}/config.json")
            if len(list(folder.glob("*.done"))) != count:
                raise ValueError(f"Wrong shard count for {queue}")
            for i in range(count):
                base = f"cache/{queue}/{i:06d}"
                marker = json.loads((SOURCE / (base + ".done")).read_text())
                rows = (SOURCE / (base + ".rows.tsv")).read_bytes().splitlines(keepends=True)
                feat = SOURCE / (base + ".feat.f16")
                if len(rows) != marker["rows"] or feat.stat().st_size != len(rows) * 768 * 2:
                    raise ValueError(f"Invalid row count in {base}")
                if queue in ("q1_val", "q3_coco"):
                    keep = np.array([r.split(b"\t", 2)[1] == b"G" for r in rows], dtype=bool)
                    if keep.sum() != marker["gt"]:
                        raise ValueError(f"Wrong GT count in {base}")
                    x = np.fromfile(feat, dtype="<f2").reshape(-1, 768)
                    out.writestr(base + ".feat.f16", x[keep].tobytes())
                    rows = itertools.compress(rows, keep)
                    marker.update(rows=marker["gt"], proposals=0)
                else:
                    out.write(feat, base + ".feat.f16")
                out.writestr(base + ".rows.tsv", b"".join(rows))
                out.writestr(base + ".done", json.dumps(marker))
            print(queue, count, "shards")
        # Keep the annotations and split metadata needed by the ORE wrapper.
        index = SOURCE / "data/index"
        for pattern in (
            "images.jsonl",
            "index_summary.json",
            "eval/Annotations/*.xml",
            "eval/ImageSets/Main/*.txt",
            "queues/q*.txt",
        ):
            for path in index.glob(pattern):
                if path.resolve() != path:
                    raise ValueError(f"Linked file in Explorer index: {path}")
                out.write(path, path.relative_to(SOURCE), compress_type=zipfile.ZIP_DEFLATED)
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    tmp.rename(OUTPUT)
    OUTPUT.with_suffix(".sha256").write_text(digest + "\n")
    print(OUTPUT.stat().st_size, digest)


if __name__ == "__main__":
    pack()
