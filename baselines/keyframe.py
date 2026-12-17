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
    return np.fromiter(
        (
            ("t1_train" in roles.get(i, ())) and "test" not in roles[i] and "val" not in roles[i]
            for i in P["image_id"]
        ),
        bool,
        len(P["image_id"]),
    )


def fit_object_space(X, k, max_rows=200000, seed=0):
    """PCA object space of dimension k from prepped rows X (no labels): mean, basis (D x k), and the per-dimension
    variance of what the projection drops (s2_off over d_off = D - k dimensions)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    if k >= X.shape[1]:
        # no projection: the rows stay as they are (centred), nothing is dropped and no basis is stored
        d = X.shape[1]
        return {
            "mean": X.mean(0),
            "basis": np.eye(d, dtype=np.float32),
            "k": d,
            "d_off": 0,
            "s2_off": 1e-6,
            "fit_rows": len(X),
            "identity": True,
        }
    if len(X) > max_rows:
        X = X[np.sort(rng.choice(len(X), max_rows, replace=False))]
    mean = X.mean(0)
    Xc = (X - mean).astype(np.float64)
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / len(Xc))
    basis = evecs[:, ::-1][:, :k].astype(np.float32)  # largest eigenvalues first
    d = X.shape[1]
    dropped = float(evals[::-1][k:].sum())
    return {
        "mean": mean,
        "basis": basis,
        "k": k,
        "d_off": d - k,
        "s2_off": max(dropped / max(d - k, 1), 1e-6),
        "fit_rows": len(X),
    }


def save_space(path, space):
    """Omit the redundant identity matrix for a full-dimensional model."""
    np.savez(
        path,
        mean=space["mean"],
        s2_off=space["s2_off"],
        d_off=space["d_off"],
        **({} if space.get("identity") else {"basis": space["basis"]}),
    )


def load_space(path):
    """Read current and legacy PCA files, including full-rank rotations."""
    with np.load(path, allow_pickle=False) as sp:
        mean = sp["mean"]
        basis = sp["basis"] if "basis" in sp else np.eye(mean.size, dtype=np.float32)
        dropped = int(sp["d_off"])
        if basis.shape != (mean.size, mean.size - dropped):
            raise ValueError("invalid PCA dimensions")
        return dict(
            mean=mean,
            basis=basis,
            k=basis.shape[1],
            s2_off=float(sp["s2_off"]),
            d_off=dropped,
            identity=dropped == 0 and np.array_equal(basis, np.eye(mean.size)),
        )


def project(X, space):
    """Rows of K numbers in the object space plus the squared length the projection dropped, as float32 (n x K+1)."""
    Xc = np.asarray(X, np.float32) - space["mean"]
    Z = Xc if space.get("identity") else Xc @ space["basis"]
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


def read_task(path):
    """Rows of a TSK1 file: (labels, K numbers per row)."""
    with open(path, "rb") as f:
        b = f.read()
    assert b[:4] == b"TSK1"
    n = int(np.frombuffer(b, "<u8", 1, 4)[0])
    k, na = (int(v) for v in np.frombuffer(b, "<u4", 2, 12))
    rows = np.frombuffer(b, dtype=[("label", "<u4"), ("x", "<f4", (k,))], count=n, offset=20 + 4 * na)
    return rows["label"].astype(int), rows["x"].copy()


def fit_offsets(S, y, seen, iters=300, damp=0.5, min_rows=10, cap_q=0.99):
    """Per-class offsets in bits so that labelled rows are predicted in their true class proportions.

    S: minus bits per class of the rows (pseudo-examples or calibration boxes), y: their classes. A fixed-point prior
    adjustment, not gradient training: each pass moves every fitted class's offset by log2(wanted share / predicted share),
    damped. Two guards keep it finite. Classes with fewer than `min_rows` rows are not fitted and keep 0, since a share
    measured on a handful of rows says little. Offsets are clipped to plus or minus the `cap_q` quantile of the gap between
    the best score and the true class's score, the largest correction nearly any row needs; without the cap a class that
    never wins keeps rising. Offsets are centred to mean 0 over the fitted classes; other classes get 0."""
    seen = np.asarray(seen)
    y = np.asarray(y)
    fit = np.array([(y == c).sum() >= min_rows for c in seen])
    out = np.zeros(S.shape[1])
    if fit.sum() < 2:
        return out
    L = S[:, seen].astype(np.float64)
    L = np.where(np.isfinite(L), L, -1e9)
    want = np.array([(y == c).mean() for c in seen])
    rows = np.isin(y, seen)
    own = L[rows, np.searchsorted(seen, y[rows])]
    cap = max(float(np.quantile(L[rows].max(1) - own, cap_q)), 1.0) if rows.any() else 1.0
    b = np.zeros(len(seen))
    for _ in range(iters):
        z = (L + b) * np.log(2)
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        got = np.maximum(p.mean(0), 1e-9)
        b[fit] += damp * np.log2(np.maximum(want[fit], 1e-9) / got[fit])
        b[fit] -= b[fit].mean()
        b = np.clip(b, -cap, cap)
    b[~fit] = 0.0
    out[seen] = b
    return out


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

    def __init__(
        self,
        space,
        workdir,
        r=16,
        growth="dl",
        q=16.0,
        z=3.0,
        shrink=300.0,
        pool=40,
        seed=0,
        threads=None,
        null=False,
        bias=False,
        bias_per_class=200,
    ):
        """null: also keep a class-agnostic "any object" memory (one keyframe per task, growth one) for the null-model
        threshold rule. It is learned from the same boxes with their labels dropped.

        bias: one offset per class in bits (`fit_offsets`), refit after each task, so that new classes' keyframes
        cannot take over old classes' regions unchecked. "pseudo" (or True) fits them on pseudo-examples drawn from the
        keyframes right after learning; "cal" fits them in `tune` on the calibration boxes of the classes seen so far.
        The offsets apply to `scores` and to the S of `scores_ext`, so every threshold rule sees them."""
        super().__init__()
        self.space, self.workdir = space, workdir
        self.r, self.growth, self.q, self.z, self.shrink, self.pool, self.seed = (
            r,
            growth,
            q,
            z,
            shrink,
            pool,
            seed,
        )
        self.threads = threads
        self.name = f"keyframe_K{space['k']}_r{r}_{growth}"
        self.state, self.deltas, self.info, self.steps = None, None, None, []
        self.null, self.null_state, self.null_info = null, None, None
        self.off = np.zeros(3)  # count, sum and sum of squares of the dropped-part bits of every learned row
        self.bias = "pseudo" if bias is True else (bias or False)
        if self.bias not in (False, "pseudo", "cal"):
            raise ValueError(f"unknown bias source {bias}")
        self.bias_per_class = bias_per_class
        if self.bias:
            self.name += "_bias" if self.bias == "pseudo" else "_calbias"
        self.offsets, self.bias_info = np.zeros(M.N_CLASSES), None
        os.makedirs(workdir, exist_ok=True)

    def _run(self, args):
        """Run kfmem and return its stdout; any failure stops the run with kfmem's message."""
        p = subprocess.run([binary()] + [str(a) for a in args], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"kfmem {args[0]} failed: {p.stderr.strip()}")
        return p.stdout

    def learn(self, task, X, y):
        """Pass the labeled task to Rust and record the post-sleep state."""
        y = np.asarray(y)
        self._register(y)
        n = len(self.steps)
        task_file = os.path.join(self.workdir, f"task{task + 1}.tsk")
        P = project(X, self.space)
        ob = self.off_bits(P[:, -1]).astype(np.float64)
        self.off += [len(ob), ob.sum(), (ob * ob).sum()]
        write_task(task_file, P[:, :-1], y, data.task_classes(task))
        out, deltas = (
            os.path.join(self.workdir, f"state{n + 1}.kfm"),
            os.path.join(self.workdir, f"deltas{n + 1}.kfd"),
        )
        args = ["step", "--task", task_file, "--out", out, "--deltas-out", deltas]
        if self.state:
            args += ["--state", self.state]
        else:
            args += [
                "--k",
                self.space["k"],
                "--r",
                self.r,
                "--growth",
                self.growth,
                "--q",
                self.q,
                "--z",
                self.z,
                "--shrink",
                self.shrink,
                "--pool",
                self.pool,
                "--seed",
                self.seed + 1,
                "--s2-off",
                self.space["s2_off"],
                "--d-off",
                self.space["d_off"],
            ]
        self.info = json.loads(self._run(args))
        os.remove(task_file)  # the features are in the cache already; keep only the memory
        self.state, self.deltas = out, deltas
        self.steps.append(self.info)
        if self.null:
            # section: the "any object" memory, one class (0) holding every box of the task
            nfile = os.path.join(self.workdir, f"null_task{task + 1}.tsk")
            write_task(nfile, P[:, :-1], np.zeros(len(P), int), [0])
            nout = os.path.join(self.workdir, f"null_state{n + 1}.kfm")
            args = ["step", "--task", nfile, "--out", nout]
            if self.null_state:
                args += ["--state", self.null_state]
            else:
                args += [
                    "--k",
                    self.space["k"],
                    "--r",
                    self.r,
                    "--growth",
                    "one",
                    "--q",
                    self.q,
                    "--z",
                    self.z,
                    "--shrink",
                    self.shrink,
                    "--pool",
                    self.pool,
                    "--seed",
                    self.seed + 2,
                    "--s2-off",
                    self.space["s2_off"],
                    "--d-off",
                    self.space["d_off"],
                ]
            self.null_info = json.loads(self._run(args))
            os.remove(nfile)
            self.null_state = nout
        if self.bias == "pseudo":
            self._fit_bias(n + 1)

    def off_bits(self, e):
        """Bits of the dropped part of rows with squared dropped length e (the same formula as Mem::off_bits)."""
        d, s2 = self.space["d_off"], self.space["s2_off"]
        if d == 0:
            return np.zeros(len(e), np.float32)
        return (0.5 * (np.maximum(e, 0) / s2 + d * np.log(s2)) / np.log(2)).astype(np.float32)

    def off_stats(self):
        """(mean, standard deviation) of the dropped-part bits of the learned rows."""
        n, s, ss = self.off
        m = s / max(n, 1)
        return m, max(np.sqrt(max(ss / max(n, 1) - m * m, 0.0)), 1e-3)

    def scores_ext(self, X):
        """Everything the threshold rules can use, from one pass: S (minus bits per class), Z (gate z-score per class),
        off (dropped-part bits per row) and, with null=True, N (minus bits under the "any object" memory)."""
        n = len(X)
        if self.state is None:
            S = np.full((n, M.N_CLASSES), M.NEG, np.float32)
            return {"S": S, "Z": S.copy(), "off": np.zeros(n, np.float32), "N": None}
        P = project(X, self.space)
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            q, o, zo = os.path.join(tmp, "q.qry"), os.path.join(tmp, "s.f32"), os.path.join(tmp, "z.f32")
            write_queries(q, P)
            args = ["score", "--state", self.state, "--queries", q, "--out", o, "--z-out", zo]
            if self.threads:
                args += ["--threads", self.threads]
            self._run(args)
            out = {
                "S": np.fromfile(o, "<f4").reshape(n, M.N_CLASSES),
                "Z": np.fromfile(zo, "<f4").reshape(n, M.N_CLASSES),
                "off": self.off_bits(P[:, -1]),
                "N": None,
            }
            if self.null_state:
                self._run(["score", "--state", self.null_state, "--queries", q, "--out", o])
                out["N"] = np.fromfile(o, "<f4").reshape(n, M.N_CLASSES)[:, 0].copy()
        if self.bias:
            out["S"] = out["S"] + self.offsets.astype(np.float32)
        return out

    def null_parts(self):
        """Stored numbers of the "any object" memory (counted only by the null-model rule)."""
        i = self.null_info or {"keyframes": 0, "directions": 0}
        return B.keyframe_parts(i["keyframes"], self.space["k"], self.r, n_directions=i["directions"])

    def tune(self, Xval, yval):
        """With bias "cal": refit the offsets on calibration boxes of the seen classes (their labels only)."""
        if self.bias != "cal" or self.state is None:
            return
        yval = np.asarray(yval)
        S = self._raw_scores(project(Xval, self.space))
        self.offsets = fit_offsets(S, yval, self.seen)
        new = np.isin(yval, data.task_classes(len(self.steps) - 1))
        every = np.ones(len(yval), bool)
        acc = lambda T, w: float((T.argmax(1)[w] == yval[w]).mean()) if w.any() else float("nan")
        self.bias_info = {
            "cal_rows": len(yval),
            "cal_acc_before": acc(S, every),
            "cal_acc_after": acc(S + self.offsets, every),
            "cal_old_acc_before": acc(S, ~new),
            "cal_old_acc_after": acc(S + self.offsets, ~new),
            "cal_new_acc_before": acc(S, new),
            "cal_new_acc_after": acc(S + self.offsets, new),
            "offset_range": float(np.ptp(self.offsets[self.seen])),
        }
        np.save(os.path.join(self.workdir, f"offsets{len(self.steps)}.npy"), self.offsets)

    def _fit_bias(self, n):
        """Draw pseudo-examples from the saved keyframes, score them, and refit the per-class offsets."""
        f = os.path.join(self.workdir, f"pseudo{n}.tsk")
        self._run(
            [
                "sample",
                "--state",
                self.state,
                "--per-class",
                self.bias_per_class,
                "--seed",
                self.seed + 100 + n,
                "--out",
                f,
            ]
        )
        y, Z = read_task(f)
        os.remove(f)
        S = self._raw_scores(np.concatenate([Z, np.zeros((len(Z), 1), np.float32)], 1))
        self.offsets = fit_offsets(S, y, self.seen)
        acc = lambda T: float((T.argmax(1) == y).mean())
        self.bias_info = {
            "pseudo_rows": len(y),
            "pseudo_acc_before": acc(S),
            "pseudo_acc_after": acc(S + self.offsets),
            "offset_range": float(np.ptp(self.offsets[self.seen])),
        }
        np.save(os.path.join(self.workdir, f"offsets{n}.npy"), self.offsets)

    def scores(self, X):
        """Score seen classes by negative code length and apply any calibrated offsets."""
        if self.state is None:
            return np.full((len(X), M.N_CLASSES), M.NEG, np.float32)
        S = self._raw_scores(project(X, self.space))
        return (S + self.offsets.astype(np.float32)) if self.bias else S

    def _raw_scores(self, Q):
        """kfmem scores (minus bits per class) of rows already in object space (K numbers plus the dropped length)."""
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            q, o = os.path.join(tmp, "q.qry"), os.path.join(tmp, "s.f32")
            write_queries(q, Q)
            args = ["score", "--state", self.state, "--queries", q, "--out", o]
            if self.threads:
                args += ["--threads", self.threads]
            self._run(args)
            return np.fromfile(o, "<f4").reshape(len(Q), M.N_CLASSES)

    def _basis_floats(self):
        # an identity space stores only its mean
        """Count the stored projection and mean, omitting the implicit identity basis."""
        return self.space["mean"].size + (0 if self.space.get("identity") else self.space["basis"].size)

    def checkpoint_bytes(self, rule):
        """Actual files for the current dictionary, plus all delta files when retained."""
        files = [self.state, os.path.join(os.path.dirname(self.workdir), "object_space.npz")]
        if rule.startswith("null:"):
            files.append(self.null_state)
        if self.bias:
            files.append(os.path.join(self.workdir, f"offsets{len(self.steps)}.npy"))
        state = sum(map(os.path.getsize, files))
        deltas = sum(
            os.path.getsize(os.path.join(self.workdir, f"deltas{i + 1}.kfd")) for i in range(len(self.steps))
        )
        return {"checkpoint_bytes": state, "checkpoint_bytes_with_deltas": state + deltas}

    def parts(self):
        """What inference needs: keyframes and the object-space basis (deltas dropped), plus the offsets with bias."""
        i = self.info or {"keyframes": 0, "directions": 0}
        p = B.keyframe_parts(
            i["keyframes"],
            self.space["k"],
            self.r,
            n_directions=i["directions"],
            shared_basis_dim=self._basis_floats(),
        )
        return {"memory": p, "offsets": B.Floats(len(self.seen))} if self.bias else p

    def parts_with_deltas(self):
        """The same plus every compressed member's coefficients."""
        i = self.info or {"keyframes": 0, "directions": 0, "delta_floats": 0}
        p = B.keyframe_parts(
            i["keyframes"],
            self.space["k"],
            self.r,
            n_directions=i["directions"],
            delta_floats=i["delta_floats"],
            shared_basis_dim=self._basis_floats(),
        )
        return {"memory": p, "offsets": B.Floats(len(self.seen))} if self.bias else p
