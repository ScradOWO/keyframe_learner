"""Atharva Keskar, Romit Basak, Darshan Kedari · 2026-12-15 · CS 7170 Advanced Perception
Compare the keyframe memory and baselines on the same COCO crops over four tasks of 20 classes.
We introduce background in Task 1 and tune linear weight decay and LDA shrinkage on calibration images.

After each task we measure accuracy on the first 20 classes and on all classes seen so far.
The final columns let background compete with all 80 object classes. Memory costs use two bytes per value.

Use scripts/noise_local_sweep.sh to prepare the feature copies and train each method. To score
an existing copy, set COCO_FEATS_OUT to the directory containing memory_inc1.bin through memory_inc4.bin.
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import coco_scores as cd

BG, D, NCLS = 80, 768, 81
# KF_TASKS=1: task 1 only (the VOC pilot: 20 VOC classes + background, nothing to add later)
TASKS = [
    list(range(20 * i, 20 * (i + 1))) + ([BG] if i == 0 else [])
    for i in range(int(os.environ.get("KF_TASKS", 4)))
]
DEV = cd.DEV
MB = lambda floats: floats * 2 / 1e6


def load(names, cal):
    """Select training or calibration crops and normalize each row."""
    Xs, ys = [], []
    for n in names:
        X, r = cd.read(n)
        k = cd.is_cal(r) == cal
        Xs.append(X[k])
        ys.append(r[k, 5].astype(int))
    return cd.normalize(np.concatenate(Xs)), torch.as_tensor(np.concatenate(ys), device=DEV)


Xtr, ytr = load(
    ["train_gt", "train_pos", "train_bg", "train_hneg"], cal=False
)  # the memory's default training set
Xcal, ycal = load(["train_gt", "train_bg"], cal=True)  # hyperparameters only
G, g = cd.read("test_gt")
B, b = cd.read("test_bg")
Xte, yte = (
    cd.normalize(np.concatenate([G, B])),
    torch.as_tensor(np.concatenate([g[:, 5], b[:, 5]]).astype(int), device=DEV),
)
# A teacher can leave classes unnamed. Never fit a mean on zero examples.
seen_after = [cd.observed_classes(ytr, sum(TASKS[: t + 1], [])) for t in range(len(TASKS))]


def masked(S, seen):
    """Limit prediction to the eligible labels."""
    out = torch.full_like(S, -float("inf"))
    out[:, seen] = S[:, seen]
    return out


def report(name, size, per_task_scores):
    """per_task_scores[t] = N_test x 81 scores (higher = better) after task t. Objects only = the standard
    class-incremental test (seen object classes compete, background left out); then, after task 4, objects and
    background boxes with background competing (81-way), and their mean."""
    obj = yte != BG
    t1, allseen = [], []
    for t, S in enumerate(per_task_scores):
        # Unnamed classes still count in the denominator, but cannot win a prediction.
        eligible = [c for c in seen_after[t] if c != BG]
        if not torch.isfinite(S[:, eligible]).all():
            raise ValueError(f"{name} produced non-finite scores for observed classes at task {t + 1}")
        p = masked(S, eligible).argmax(1)
        k1, ks = obj & (yte < 20), obj & (yte < 20 * (t + 1))
        t1.append(100 * (p[k1] == yte[k1]).float().mean().item())
        allseen.append(100 * (p[ks] == yte[ks]).float().mean().item())
    p81 = masked(per_task_scores[-1], seen_after[-1]).argmax(
        1
    )  # classes never seen (none after T4) cannot win
    o81, bgacc = (
        100 * (p81[obj] == yte[obj]).float().mean().item(),
        100 * (p81[~obj] == BG).float().mean().item(),
    )
    print(
        f"{name:<40}{size:7.2f} | "
        + " ".join(f"{v:5.1f}" for v in t1)
        + " | "
        + " ".join(f"{v:5.1f}" for v in allseen)
        + f" | {o81:5.1f} {bgacc:5.1f} {(o81 + bgacc) / 2:5.1f}",
        flush=True,
    )


print(
    f"train {len(Xtr)} crops | test {len(Xte)} boxes ({int((yte != BG).sum())} objects) | tasks: 20 classes each, background in task 1"
)
print(
    f"{'':<40}{'':>7} | objects only (standard class-incremental)          | after T4, background competing"
)
print(f"{'method':<40}{'MB f16':>7} | task-1 after T1..T4     | all seen after T1..T4   | objects  bg  mean")

# keyframe memory (exported by coco-inc after each task): score = minus bits, unseen classes have none
S, kf_floats = [], 0
for t in range(len(TASKS)):
    m = cd.load_memory(os.path.join(cd.FEATS, f"memory_inc{t + 1}.bin"))
    L, bb = cd.class_bits(m, Xte)
    S.append(-torch.as_tensor(np.concatenate([L, bb[:, None]], 1), device=DEV))
    r = (m["lam"] != 1).sum(1).cpu().numpy()
    kf_floats = int((D * (1 + r) + r + 3).sum())
report("keyframe memory", MB(kf_floats), S)

# NCM: one mean per class
S = []
for t in range(len(TASKS)):
    mu = torch.zeros(NCLS, D, device=DEV)
    for c in seen_after[t]:
        mu[c] = Xtr[ytr == c].mean(0)
    S.append(-(torch.cdist(Xte, mu) ** 2))
report("NCM (class means)", MB(NCLS * D), S)


# SLDA: class means + one shared covariance, streaming-exact (= computed from all data seen so far)
def slda(X, y, seen, eps):
    """Fit the shared covariance only on labels available in this task."""
    mu = torch.zeros(NCLS, D, device=DEV, dtype=torch.float64)
    Z = torch.zeros(D, D, device=DEV, dtype=torch.float64)
    n = 0
    for c in seen:
        x = X[y == c].double()
        mu[c] = x.mean(0)
        d = x - mu[c]
        Z += d.T @ d
        n += len(x)
    Sig = Z / n
    Sig = (1 - eps) * Sig + eps * torch.trace(Sig) / D * torch.eye(D, device=DEV, dtype=torch.float64)
    W = torch.linalg.solve(Sig, mu.T).T  # 81 x D
    bias = -0.5 * (W * mu).sum(1)
    return lambda Q: (Q.double() @ W.T + bias).float()


def acc81(f, seen):
    """Select hyperparameters using only known calibration labels."""
    keep = torch.isin(ycal, torch.tensor(seen, device=DEV))
    return (masked(f(Xcal[keep]), seen).argmax(1) == ycal[keep]).float().mean().item()


S = []
for seen in seen_after:
    eps = max((1e-4, 1e-2, 0.1, 0.5), key=lambda e: acc81(slda(Xtr, ytr, seen, e), seen))
    S.append(slda(Xtr, ytr, seen, eps)(Xte))
report(f"SLDA (shared covariance, eps={eps:g})", MB(NCLS * D + D * (D + 1) // 2), S)


# linear heads (softmax over seen classes, AdamW, 30 epochs per task)
def train(W, X, y, seen, epochs=30, wd=1e-4, seed=0):
    """Fit the linear baseline on the supplied rows."""
    if not len(y):
        return W
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(W.parameters(), lr=1e-3, weight_decay=wd)
    mask = torch.full((NCLS,), -float("inf"), device=DEV)
    mask[seen] = 0
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 1024):
            j = perm[i : i + 1024]
            loss = torch.nn.functional.cross_entropy(W(X[j] / D**0.5) + mask, y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W


def head():
    """Seed a fresh linear head."""
    torch.manual_seed(0)
    return torch.nn.Linear(D, NCLS).to(DEV)


@torch.no_grad()
def scores(W):
    """Score the fixed test boxes."""
    return W(Xte / D**0.5)


in_task = lambda t: torch.isin(ytr, torch.tensor(TASKS[t], device=DEV))
# Choose weight decay on task 1 before later classes become available.
first = in_task(0)
wd = max(
    (1e-4, 1e-2),
    key=lambda w: acc81(
        lambda Q: train(head(), Xtr[first], ytr[first], seen_after[0], wd=w)(Q / D**0.5), seen_after[0]
    ),
)

S = []
for t in range(len(TASKS)):  # joint: retrained from scratch on all data seen so far (needs every old example)
    k = torch.isin(ytr, torch.tensor(seen_after[t], device=DEV))
    S.append(scores(train(head(), Xtr[k], ytr[k], seen_after[t], wd=wd)))
report(
    f"linear, joint (keeps all data, wd={wd:g})",
    MB(int(torch.isin(ytr, torch.tensor(seen_after[-1], device=DEV)).sum()) * D),
    S,
)

W, S = head(), []
for t in range(len(TASKS)):  # fine-tune: each task's data only, no stored examples
    k = in_task(t)
    S.append(scores(train(W, Xtr[k], ytr[k], seen_after[t], wd=wd)))
report("linear, task by task, no replay", MB(NCLS * (D + 1)), S)


def replay(budget_floats, seed=0):
    """The head and retained feature vectors share one parameter-storage budget."""
    rng = np.random.default_rng(seed)
    cap = max(0, budget_floats - NCLS * (D + 1)) // D
    W, buf, S = head(), {}, []
    for t in range(len(TASKS)):
        k = torch.where(in_task(t))[0]
        old = torch.cat([v for v in buf.values()]) if buf else torch.zeros(0, dtype=torch.long, device=DEV)
        idx = torch.cat([k, old])
        S.append(scores(train(W, Xtr[idx], ytr[idx], seen_after[t], wd=wd)))
        quota = cap // len(seen_after[t])
        for c in TASKS[t]:
            pool = torch.where(ytr == c)[0].cpu().numpy()
            buf[c] = torch.as_tensor(rng.choice(pool, min(quota, len(pool)), replace=False), device=DEV)
        for c in buf:
            buf[c] = buf[c][:quota]
    return S, sum(len(v) for v in buf.values())


S, cap = replay(kf_floats)
report(f"linear + replay, same MB ({cap} examples)", MB(cap * D + NCLS * (D + 1)), S)
S, cap = replay(kf_floats + 1_590_000)  # + the memory's compressed P-frames (8.2 MB in total)
report(f"linear + replay, including delta budget ({cap})", MB(cap * D + NCLS * (D + 1)), S)

# 1-NN on every training crop seen so far
S = []
for t in range(len(TASKS)):
    k = torch.isin(ytr, torch.tensor(seen_after[t], device=DEV))
    Xs, ys = Xtr[k], ytr[k]
    out = torch.full((len(Xte), NCLS), -float("inf"), device=DEV)
    for i in range(0, len(Xte), 1024):
        d = torch.cdist(Xte[i : i + 1024], Xs)
        per = torch.full((len(d), NCLS), float("inf"), device=DEV)
        per.scatter_reduce_(1, ys.expand(len(d), -1), d, "amin")
        out[i : i + 1024] = -per
    S.append(out)
report("1-NN (keeps every crop)", MB(int(k.sum()) * D), S)
