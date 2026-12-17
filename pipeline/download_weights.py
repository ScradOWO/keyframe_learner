"""Download SAM ViT-B and DINOv2 ViT-B/14 weights into $KF_ROOT/weights (run on a login node; compute nodes may be offline).

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from huggingface_hub import snapshot_download

# Use the two snapshots exercised by the standalone image demo.
for repo in (C.SAM_MODEL, C.DINO_MODEL):
    dst = os.path.join(C.WEIGHTS, repo.split("/")[-1])
    path = snapshot_download(
        repo, revision=C.REVISIONS[repo], local_dir=dst, allow_patterns=["*.json", "*.safetensors", "*.txt"]
    )
    print(repo, "->", path, sorted(os.listdir(path)))
