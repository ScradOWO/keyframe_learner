"""Save the configuration, seed and metrics for each experiment in its own results folder.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception
"""

import csv
import json
import os
import platform
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get("KF_RESULTS", os.path.join(REPO, "results"))


def git_commit():
    """Current commit hash, with '+dirty' if tracked files have uncommitted changes; 'no-git' if there is no repository."""
    try:
        h = subprocess.run(
            ["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        # A Modal worker receives the selected source files without the Git directory.
        return os.environ.get("KF_GIT_COMMIT", "no-git")


def start_run(name, config, seed):
    """Create results/<run_id>/ and write config.json (config, seed, commit, host, time). Returns the folder."""
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{name}_s{seed}"
    d = os.path.join(RESULTS, run_id)
    os.makedirs(d, exist_ok=False)
    meta = {
        "run_id": run_id,
        "name": name,
        "seed": seed,
        "git_commit": git_commit(),
        "host": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": config,
    }
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    return d


def write_metrics(run_dir, rows, name="metrics.csv"):
    """Write a list of dict rows as CSV. Every number in a report must come from one of these files."""
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(run_dir, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
