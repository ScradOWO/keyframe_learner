"""Baseline learners on the shared cache: nearest class mean, streaming LDA, 1-NN, and linear heads.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

Every learner has the same interface, so the keyframe memory can be dropped in next to them:

    learn(task, X, y)   X: float32 rows already passed through data.prep, y: ORE class indices of that task's classes
    scores(X)           N x 80 array, higher means more likely; classes not seen yet are -inf
    parts()             what the method must keep to keep learning and predicting, as input to eval.bytes.count_bytes
    tune(Xval, yval)    optional: pick hyperparameters on calibration boxes of the seen classes

The score of the best class doubles as the novelty signal for the unknown rule in detect.py (low best score = unknown),
so no method has a separate unknown head.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
import bytes as B  # noqa: E402  (eval/bytes.py: the one shared byte counter)

D = 768
N_CLASSES = 80
NEG = -np.inf


def get_torch():
    """Import torch lazily so the numpy-only learners work without it."""
    import torch

    return torch


def pick_device():
    """cuda if a GPU is visible, else cpu."""
    torch = get_torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def mask_unseen(S, seen):
    """Copy of the N x 80 score matrix with every class outside `seen` set to -inf."""
    out = np.full(S.shape[:1] + (N_CLASSES,), NEG, dtype=np.float32)
    out[:, seen] = S[:, seen]
    return out


class Learner:
    """Shared bookkeeping: which classes have been learned so far."""

    name = "learner"

    def __init__(self):
        """Start with an empty list of observed classes."""
        self.seen = []

    def tune(self, Xval, yval):
        """Default: nothing to tune."""

    def _register(self, y):
        """Track all seen classes, preserving the order used by the classifier."""
        for c in sorted(set(int(v) for v in y)):
            if c not in self.seen:
                self.seen.append(c)
        self.seen.sort()


class NCM(Learner):
    """Nearest class mean. Keeps one mean and one count per class; score is minus the squared distance to the class mean."""

    name = "ncm"

    def __init__(self):
        """Allocate one sum vector and count per class."""
        super().__init__()
        self.sum = np.zeros((N_CLASSES, D), np.float64)
        self.n = np.zeros(N_CLASSES, np.int64)

    def learn(self, task, X, y):
        """Update sufficient statistics using only the incoming boxes."""
        self._register(y)
        for c in np.unique(y):
            m = y == c
            self.sum[c] += X[m].sum(0, dtype=np.float64)
            self.n[c] += int(m.sum())

    def scores(self, X):
        """Return negative squared distances to observed class means."""
        mu = (self.sum[self.seen] / self.n[self.seen, None]).astype(np.float32)
        d2 = (X * X).sum(1, keepdims=True) - 2 * X @ mu.T + (mu * mu).sum(1)[None]
        S = np.zeros((len(X), N_CLASSES), np.float32)
        S[:, self.seen] = -d2
        return mask_unseen(S, self.seen)

    def parts(self):
        """Count one mean and one count for each observed class."""
        return B.ncm_parts(len(self.seen), D)


class SLDA(Learner):
    """Streaming LDA with a shared covariance. Each example updates class sums and one running second-moment matrix, then
    is forgotten, so the covariance equals the one computed from all data seen so far. Shrinkage `eps` pulls it toward a
    scaled identity; it is chosen on calibration boxes."""

    name = "slda"
    EPS_GRID = (1e-4, 1e-2, 0.1, 0.5)

    def __init__(self, eps=0.1):
        """Initialize class sums and the shared second moment."""
        super().__init__()
        self.eps = eps
        self.sum = np.zeros((N_CLASSES, D), np.float64)
        self.n = np.zeros(N_CLASSES, np.int64)
        self.S2 = np.zeros((D, D), np.float64)
        self._W = None

    def learn(self, task, X, y):
        """Accumulate class and covariance statistics and invalidate the cached weights."""
        self._register(y)
        X64 = X.astype(np.float64)
        self.S2 += X64.T @ X64
        for c in np.unique(y):
            m = y == c
            self.sum[c] += X64[m].sum(0)
            self.n[c] += int(m.sum())
        self._W = None

    def _fit(self):
        """Solve for the class weights from the current statistics."""
        s = self.seen
        mu = self.sum[s] / self.n[s, None]
        N = self.n[s].sum()
        cov = (self.S2 - (self.n[s, None] * mu).T @ mu) / N
        cov = (1 - self.eps) * cov + self.eps * np.trace(cov) / D * np.eye(D)
        W = np.linalg.solve(cov, mu.T).T
        self._W = (W.astype(np.float32), (-0.5 * (W * mu).sum(1)).astype(np.float32))

    def tune(self, Xval, yval):
        """Choose covariance shrinkage using known calibration boxes."""
        best, best_acc = self.eps, -1.0
        for e in self.EPS_GRID:
            self.eps, self._W = e, None
            acc = float((np.array(self.seen)[self.scores(Xval)[:, self.seen].argmax(1)] == yval).mean())
            if acc > best_acc:
                best, best_acc = e, acc
        self.eps, self._W = best, None

    def scores(self, X):
        """Apply the cached linear discriminants to the input features."""
        if self._W is None:
            self._fit()
        W, b = self._W
        S = np.zeros((len(X), N_CLASSES), np.float32)
        S[:, self.seen] = X @ W.T + b
        return mask_unseen(S, self.seen)

    def parts(self):
        """Count shared covariance and observed class statistics."""
        return B.slda_parts(len(self.seen), D)


class OneNN(Learner):
    """1-nearest-neighbour. Keeps every training example; score of a class is minus the distance to its nearest example."""

    name = "knn"

    def __init__(self, device=None):
        """Choose the search device and initialize an empty feature bank."""
        super().__init__()
        self.device = device or pick_device()
        self.X, self.y = None, None

    def learn(self, task, X, y):
        """Append every new feature and label to the search bank."""
        torch = get_torch()
        self._register(y)
        Xt = torch.as_tensor(X, dtype=torch.float16, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.long, device=self.device)
        self.X = Xt if self.X is None else torch.cat([self.X, Xt])
        self.y = yt if self.y is None else torch.cat([self.y, yt])

    def scores(self, X):
        """Find each class minimum in chunks to bound the distance matrix size."""
        torch = get_torch()
        q = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        best = torch.full((len(q), N_CLASSES), float("inf"), device=self.device)
        q2 = (q * q).sum(1, keepdim=True)
        for i in range(0, len(self.X), 65536):
            xs = self.X[i : i + 65536].float()
            d2 = q2 - 2 * q @ xs.T + (xs * xs).sum(1)[None]
            idx = self.y[i : i + 65536].expand(len(q), -1)
            best.scatter_reduce_(1, idx, d2, "amin")
        S = -best.clamp_min(0).sqrt().cpu().numpy()
        return mask_unseen(S, self.seen)

    def parts(self):
        """Charge storage for every retained feature and label."""
        return B.knn_parts(0 if self.X is None else len(self.X), D)


class LinearHead(Learner):
    """Softmax linear head on the frozen features, trained with AdamW. Three ways of using it across tasks:

    joint   retrain from scratch on every example of every seen class (stores all examples, the upper reference)
    ft      keep training the same head on the new task's examples only (no stored examples, forgets)
    replay  as ft, plus a class-balanced random buffer of old examples that fits `budget_bytes` together with the head
    """

    def __init__(self, mode, budget_bytes=None, epochs=30, wd=1e-4, lr=1e-3, seed=0, device=None):
        """Configure the training mode, optimizer settings, seed and replay limit."""
        super().__init__()
        assert mode in ("joint", "ft", "replay")
        assert mode != "replay" or budget_bytes, "replay needs a byte budget"
        self.mode, self.budget, self.epochs, self.wd, self.lr, self.seed = (
            mode,
            budget_bytes,
            epochs,
            wd,
            lr,
            seed,
        )
        self.device = device or pick_device()
        self.name = {
            "joint": "linear_joint",
            "ft": "linear_ft",
            "replay": f"linear_replay_{(budget_bytes or 0) / 10**6:.12g}MB",
        }[mode]
        self.rng = np.random.default_rng(seed)
        self.W = None
        self.all_X, self.all_y = [], []  # joint only
        self.buf = {}  # replay only: class -> (X, y) exemplars

    def _head(self):
        """Initialize the classifier on the chosen device."""
        torch = get_torch()
        torch.manual_seed(self.seed)
        return torch.nn.Linear(D, N_CLASSES).to(self.device)

    def _train(self, X, y):
        """AdamW on softmax cross-entropy over the seen classes (unseen logits masked out)."""
        torch = get_torch()
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device) / D**0.5
        yt = torch.as_tensor(y, dtype=torch.long, device=self.device)
        mask = torch.full((N_CLASSES,), float("-inf"), device=self.device)
        mask[self.seen] = 0
        opt = torch.optim.AdamW(self.W.parameters(), lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g).to(self.device)
            for i in range(0, len(Xt), 1024):
                j = perm[i : i + 1024]
                loss = torch.nn.functional.cross_entropy(self.W(Xt[j]) + mask, yt[j])
                opt.zero_grad()
                loss.backward()
                opt.step()

    def learn(self, task, X, y):
        """Select joint, new-only or replay data and update the classifier."""
        self._register(y)
        if self.mode == "joint":
            self.all_X.append(X)
            self.all_y.append(y)
            self.W = self._head()
            self._train(np.concatenate(self.all_X), np.concatenate(self.all_y))
            return
        if self.W is None:
            self.W = self._head()
        if self.mode == "ft":
            self._train(X, y)
            return
        old = list(self.buf.values())
        Xa = np.concatenate([X] + [b[0] for b in old])
        ya = np.concatenate([y] + [b[1] for b in old])
        self._train(Xa, ya)
        quota = self.capacity() // len(self.seen)
        for c in np.unique(y):  # new classes enter the buffer, then every class is cut to the new quota
            pool = np.where(y == c)[0]
            pick = self.rng.choice(pool, min(quota, len(pool)), replace=False)
            self.buf[int(c)] = (X[pick], y[pick])
        for c in self.buf:
            self.buf[c] = (self.buf[c][0][:quota], self.buf[c][1][:quota])

    def capacity(self):
        """Number of exemplars that fit beside the head in the byte budget (f16 features plus a one-byte label)."""
        head = B.count_bytes(B.linear_head_parts(len(self.seen), D))
        return max(0, int((self.budget - head) // (D * B.FLOAT_BYTES + 1)))

    def scores(self, X):
        """Return logits for the classes the head has learned."""
        torch = get_torch()
        with torch.no_grad():
            out = self.W(torch.as_tensor(X, dtype=torch.float32, device=self.device) / D**0.5).cpu().numpy()
        return mask_unseen(out, self.seen)

    def parts(self):
        """Count the classifier and any examples needed for later updates."""
        if self.mode == "joint":
            return B.replay_parts(len(self.seen), sum(len(a) for a in self.all_y), D)
        if self.mode == "ft":
            return B.linear_head_parts(len(self.seen), D)
        return B.replay_parts(len(self.seen), sum(len(b[1]) for b in self.buf.values()), D)


def pick_linear_hparams(X, y, Xval, yval, lrs=(1e-3, 1e-2, 1e-1), wds=(1e-4, 1e-2), epochs=30, device=None):
    """Learning rate and weight decay for the linear heads: the pair with the best joint-head accuracy on calibration
    boxes. X, y: every training example of the classes in Xval's labels. Returns (lr, wd, accuracy)."""
    best = (lrs[0], wds[0], -1.0)
    for lr in lrs:
        for wd in wds:
            h = LinearHead("joint", lr=lr, wd=wd, epochs=epochs, device=device)
            h.learn(0, X, y)
            acc = float((h.scores(Xval).argmax(1) == yval).mean())
            if acc > best[2]:
                best = (lr, wd, acc)
    return best
