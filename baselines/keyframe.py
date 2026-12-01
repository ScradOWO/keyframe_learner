"""The keyframe memory (Rust, memory/) as a learner with the same interface as the baselines.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-29
CS 7170 Advanced Perception

The memory itself, including every bit computation, lives in the `kfmem` binary built from memory/. This module only
moves data in and out:

  * `fit_object_space` fits the shared PCA object space once, on unlabelled SAM proposals of task-1 training images
    (images in the test or calibration lists are excluded), and freezes it.
  * `KeyframeMemory.learn` projects a task's boxes into that space, writes them as a TSK1 file and runs `kfmem step`,
    which learns the task, sleeps and saves the state (KFM2) and the deltas (KFD1) separately.
  * `KeyframeMemory.scores` writes query rows as a QRY1 file and runs `kfmem score`, which returns minus bits per class.

File formats: docs/cache_format.md. Design and the description-length rule: docs/memory.md.
"""
import json
import os
import subprocess
import tempfile

import numpy as np

import data
import methods as M
import bytes as B

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = os.path.join(REPO, "memory", "target", "release", "kfmem")


def binary():
    """Path of the kfmem binary ($KF_MEM_BIN, or memory/target/release/kfmem)."""
    path = os.environ.get("KF_MEM_BIN", DEFAULT_BIN)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: build it with `cargo build --release` in memory/")
    return path


def space_rows(P, roles):
    """Mask of proposal rows the object space may be fitted on: task-1 training images outside the test and calibration lists."""
    return np.fromiter((("t1_train" in roles.get(i, ())) and "test" not in roles[i] and "val" not in roles[i]
                        for i in P["image_id"]), bool, len(P["image_id"]))


def fit_object_space(X, k, max_rows=200000, seed=0):
    """PCA object space of dimension k from prepped rows X (no labels): mean, basis (D x k), and the per-dimension
    variance of what the projection drops (s2_off over d_off = D - k dimensions)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    if len(X) > max_rows:
        X = X[np.sort(rng.choice(len(X), max_rows, replace=False))]
    mean = X.mean(0)
    Xc = (X - mean).astype(np.float64)
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / len(Xc))
    basis = evecs[:, ::-1][:, :k].astype(np.float32)  # largest eigenvalues first
    d = X.shape[1]
    dropped = float(evals[::-1][k:].sum())
    return {"mean": mean, "basis": basis, "k": k, "d_off": d - k, "s2_off": max(dropped / max(d - k, 1), 1e-6),
            "fit_rows": len(X)}


def project(X, space):
    """Rows of K numbers in the object space plus the squared length the projection dropped, as float32 (n x K+1)."""
    Xc = np.asarray(X, np.float32) - space["mean"]
    Z = Xc @ space["basis"]
    e = np.maximum((Xc * Xc).sum(1) - (Z * Z).sum(1), 0.0)
    return np.concatenate([Z, e[:, None]], 1).astype("<f4")


def write_task(path, Z, y, allowed):
    """TSK1 file: magic, rows, K, allowed classes, then per row its label and K numbers."""
    Z = np.ascontiguousarray(Z, "<f4")
    rows = np.zeros(len(Z), dtype=[("label", "<u4"), ("x", "<f4", (Z.shape[1],))])
    rows["label"], rows["x"] = y, Z
    with open(path, "wb") as f:
        f.write(b"TSK1")
        f.write(np.array([len(Z)], "<u8").tobytes())
        f.write(np.array([Z.shape[1], len(allowed)], "<u4").tobytes())
        f.write(np.asarray(allowed, "<u4").tobytes())
        f.write(rows.tobytes())


def write_queries(path, Q):
    """QRY1 file: magic, rows, K, then per row K numbers and the dropped squared length."""
    Q = np.ascontiguousarray(Q, "<f4")
    with open(path, "wb") as f:
        f.write(b"QRY1")
        f.write(np.array([len(Q)], "<u8").tobytes())
        f.write(np.array([Q.shape[1] - 1], "<u4").tobytes())
        f.write(Q.tobytes())


class KeyframeMemory(M.Learner):
    """The Rust keyframe memory. One instance holds one memory, learned task by task; its states stay in `workdir`."""

    def __init__(self, space, workdir, r=16, growth="dl", q=16.0, z=3.0, shrink=300.0, pool=40, seed=0, threads=None):
        super().__init__()
        self.space, self.workdir = space, workdir
        self.r, self.growth, self.q, self.z, self.shrink, self.pool, self.seed = r, growth, q, z, shrink, pool, seed
        self.threads = threads
        self.name = f"keyframe_K{space['k']}_r{r}_{growth}"
        self.state, self.deltas, self.info, self.steps = None, None, None, []
        os.makedirs(workdir, exist_ok=True)

    def _run(self, args):
        """Run kfmem and return its stdout; any failure stops the run with kfmem's message."""
        p = subprocess.run([binary()] + [str(a) for a in args], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"kfmem {args[0]} failed: {p.stderr.strip()}")
        return p.stdout

    def learn(self, task, X, y):
        y = np.asarray(y)
        self._register(y)
        n = len(self.steps)
        task_file = os.path.join(self.workdir, f"task{task + 1}.tsk")
        write_task(task_file, project(X, self.space)[:, :-1], y, data.task_classes(task))
        out, deltas = os.path.join(self.workdir, f"state{n + 1}.kfm"), os.path.join(self.workdir, f"deltas{n + 1}.kfd")
        args = ["step", "--task", task_file, "--out", out, "--deltas-out", deltas]
        if self.state:
            args += ["--state", self.state]
        else:
            args += ["--k", self.space["k"], "--r", self.r, "--growth", self.growth, "--q", self.q, "--z", self.z,
                     "--shrink", self.shrink, "--pool", self.pool, "--seed", self.seed + 1,
                     "--s2-off", self.space["s2_off"], "--d-off", self.space["d_off"]]
        self.info = json.loads(self._run(args))
        os.remove(task_file)  # the features are in the cache already; keep only the memory
        self.state, self.deltas = out, deltas
        self.steps.append(self.info)

    def scores(self, X):
        if self.state is None:
            return np.full((len(X), M.N_CLASSES), M.NEG, np.float32)
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            q, o = os.path.join(tmp, "q.qry"), os.path.join(tmp, "s.f32")
            write_queries(q, project(X, self.space))
            args = ["score", "--state", self.state, "--queries", q, "--out", o]
            if self.threads:
                args += ["--threads", self.threads]
            self._run(args)
            return np.fromfile(o, "<f4").reshape(len(X), M.N_CLASSES)

    def _basis_floats(self):
        return self.space["basis"].size + self.space["mean"].size

    def parts(self):
        """What inference needs: keyframes and the object-space basis (deltas dropped)."""
        i = self.info or {"keyframes": 0, "directions": 0}
        return B.keyframe_parts(i["keyframes"], self.space["k"], self.r, n_directions=i["directions"],
                                shared_basis_dim=self._basis_floats())

    def parts_with_deltas(self):
        """The same plus every compressed member's coefficients."""
        i = self.info or {"keyframes": 0, "directions": 0, "delta_floats": 0}
        return B.keyframe_parts(i["keyframes"], self.space["k"], self.r, n_directions=i["directions"],
                                delta_floats=i["delta_floats"], shared_basis_dim=self._basis_floats())

