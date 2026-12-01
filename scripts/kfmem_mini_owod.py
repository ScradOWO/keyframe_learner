"""Crop-level mini M-OWODB on the local pilot features, driving Romit's kfmem (memory/) through baselines/keyframe.py.

  .venv/bin/python scripts/kfmem_mini_owod.py [K=256] [q=16] [shrink=300] [variants=base,white,lda,objpca] [seed=0]

Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-12-01. CS 7170 Advanced Perception.

Task 1 is the 20 VOC classes, learned from VOC 2007 train crops; tasks 2-4 are the M-OWODB task-2..4 classes, learned
from COCO val2017 train crops (our image split). Calibration: the cal images' crops of both datasets (VOC classes appear
in COCO images too, as in M-OWODB). Test: the test crops of both. The object space is a PCA of unlabelled task-1 crops
(VOC ground-truth and background crops), as run_baselines fits it on task-1 proposals. Only ground-truth crops are learned
and scored, so this checks labelling, interference between tasks and the unknown rule, not detection. Every fitted
statistic reads calibration crops only; test crops are only scored.

Variants (the memory itself is unchanged, only the rows it receives):
  base   kfmem exactly as in the M-OWODB runs
  white  object-space coordinates divided by their standard deviation on the PCA rows (frozen, label-free whitening)
  lda    object-space coordinates whitened by the pooled within-class covariance of task-1 rows (frozen after task 1)
  objpca the PCA fitted on task-1 ground-truth crops only, without their labels (an object-centred space)
Every bit score is recomputed in Python from each saved state (asserted equal to kfmem's own scores) and split into its
terms. On top of each memory it scores, without relearning: a dropped-part variance per keyframe (offk), one in-space
residual variance for all keyframes (cs2), labels without or with a scaled log-det (maha, alpha), per-class calibration
offsets (caloff) and one offset per task (toff). Results: docs/memory_findings.md.
"""
import os, struct, sys, time
import numpy as np, torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(REPO, d) for d in ("baselines", "eval", "pipeline")]
import common as C          # noqa: E402  M-OWODB class order
import data                 # noqa: E402
import keyframe as KF       # noqa: E402
import methods as M         # noqa: E402
import runlog               # noqa: E402

LN2 = np.log(2.0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ARGS = dict(a.split("=", 1) for a in sys.argv[1:])
K = int(ARGS.get("K", 256))
VARIANTS = ARGS.get("variants", "base,white").split(",")
SEED = int(ARGS.get("seed", 0))
Q = float(ARGS.get("q", 16))
SHRINK = float(ARGS.get("shrink", 300))  # kfmem shrinkage (pseudo-points), reused for the per-keyframe dropped-part variance
GROUPS = ["T1 voc", "T1 coco", "T2", "T3", "T4"]


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def read(ds, name):
    """(features, rows) of one crop file; rows are image id, box (4) and the dataset's own label."""
    d = os.path.join(REPO, "datasets", ds, "feats")
    rows = np.loadtxt(os.path.join(d, name + ".tsv"), delimiter="\t", ndmin=2)
    X = np.fromfile(os.path.join(d, name + ".f32"), "<f4").reshape(len(rows), 768)
    return X, rows


def ore_labels(ds, lab):
    """Dataset label indices -> ORE class indices (M-OWODB order)."""
    import json
    meta = json.load(open(os.path.join(REPO, "datasets", ds, "feats", "meta.json")))
    names = [meta["names"][str(c)] for c in meta["cats"]]
    idx = np.array([C.CLASS_INDEX[C.COCO_TO_ORE.get(n, n)] for n in names])
    return idx[lab.astype(int)]


def load():
    """Train rows per task, calibration rows and test rows (features prepped like run_baselines), plus PCA rows."""
    out = {}
    for split in ("train", "test"):
        Xv, rv = read("voc", f"{split}_gt")
        Xc, rc = read("coco", f"{split}_gt")
        yv, yc = ore_labels("voc", rv[:, 5]), ore_labels("coco", rc[:, 5])
        out[split] = (np.concatenate([Xv, Xc]), np.concatenate([yv, yc]),
                      np.concatenate([np.zeros(len(yv), bool), np.ones(len(yc), bool)]),
                      np.concatenate([rv[:, 0], rc[:, 0]]).astype(int))
    X, y, coco, img = out["train"]
    cal = img % 10 == 1  # the calibration images of both pilots (coco_detect.is_cal)
    tasks = []
    for t in range(4):
        # task 1 from VOC only; later tasks from COCO only, so VOC classes inside COCO images stay unlabelled
        keep = ~cal & np.isin(y, data.task_classes(t)) & (coco if t else ~coco)
        tasks.append((data.prep(X[keep]), y[keep]))
    Xb, rb = read("voc", "train_bg")
    pca = np.concatenate([X[~cal & ~coco], Xb[rb[:, 0].astype(int) % 10 != 1]])
    Xt, yt, ct, _ = out["test"]
    return tasks, (data.prep(X[cal]), y[cal], coco[cal]), (data.prep(Xt), yt, ct), data.prep(pca)


def group_of(y, coco):
    """Index into GROUPS: task-1 classes split by domain, later tasks by task."""
    t = y // 20
    return np.where(t == 0, np.where(coco, 1, 0), t + 1)


# ---------------------------------------------------------------------------------------------------------------------
# Object-space variants
# ---------------------------------------------------------------------------------------------------------------------
_project = KF.project


def project(X, space):
    """KF.project plus an optional frozen linear map of the K coordinates (the dropped length stays the orthonormal one)."""
    P = _project(X, space)
    if "post" in space:
        P[:, :-1] = P[:, :-1] @ space["post"]
    return P


KF.project = project  # keyframe.py looks the name up at call time, so learn and scores both use the variant


def make_space(variant, pca, task1):
    """The object space of a variant: PCA of the unlabelled rows, then nothing, a whitening or an LDA whitening."""
    if variant == "objpca":
        # the same PCA fitted on task-1 ground-truth crops only (class labels unused): an object-centred space
        return KF.fit_object_space(task1[0], K, seed=SEED)
    sp = KF.fit_object_space(pca, K, seed=SEED)
    if variant == "base":
        return sp
    Z = _project(pca, sp)[:, :-1]
    if variant == "white":
        sp["post"] = np.diag(1.0 / Z.std(0)).astype(np.float32)
    elif variant == "lda":
        X1, y1 = task1
        Z1 = _project(X1, sp)[:, :-1].astype(np.float64)
        W = sum(np.cov(Z1[y1 == c].T, bias=True) * (y1 == c).sum() for c in np.unique(y1)) / len(y1)
        W = 0.9 * W + 0.1 * np.trace(W) / K * np.eye(K)  # light shrinkage so the inverse root stays tame
        ev, V = np.linalg.eigh(W)
        sp["post"] = (V @ np.diag(ev ** -0.5) @ V.T).astype(np.float32)
    else:
        raise ValueError(variant)
    return sp


# ---------------------------------------------------------------------------------------------------------------------
# kfmem state, recomputed in Python
# ---------------------------------------------------------------------------------------------------------------------
def read_state(path):
    """A KFM2 file as arrays: per keyframe label, member count, s2, logdet, cmean, csd, anchor, variances, directions."""
    b = open(path, "rb").read()
    o = 4
    assert b[:4] == b"KFM2"

    def take(fmt):
        nonlocal o
        v = struct.unpack_from("<" + fmt, b, o)
        o += struct.calcsize("<" + fmt)
        return v
    ver, k, _r = take("III")
    take("fff"); take("II")
    s2_off, = take("f"); d_off, = take("I")
    take("f"); take("Q"); take("Q")
    nl, = take("I")
    per_label = np.array(take(f"{nl}Q"), np.float64)
    nk, = take("I")
    kfs = []
    for _ in range(nk):
        label, nr = take("II")
        ncoef, = take("Q")
        s2, logdet = take("ff")
        cm, cs = take("ff") if ver >= 2 else (np.nan, np.nan)
        mu = np.frombuffer(b, "<f4", k, o); o += 4 * k
        lam = np.frombuffer(b, "<f4", nr, o); o += 4 * nr
        U = np.frombuffer(b, "<f4", nr * k, o).reshape(nr, k); o += 4 * nr * k
        kfs.append(dict(label=label, n=ncoef, s2=s2, logdet=logdet, cmean=cm, csd=cs, mu=mu, lam=lam, U=U))
    assert o == len(b)
    return dict(kfs=kfs, per_label=per_label, s2_off=s2_off, d_off=d_off, k=k)


@torch.no_grad()
def terms(st, P, s2k=None, s2c=None, chunk=8192):
    """Per row and keyframe: Mahalanobis (in space) and bits without the share; per keyframe: share and label; per row:
    the dropped-part bits and its Mahalanobis. All in float64. With s2k (one variance of the dropped part per keyframe)
    the dropped part is charged per keyframe instead: it moves into maha and bits, and the shared terms become 0. With s2c
    every keyframe uses that one in-space residual variance (variances along directions kept above it)."""
    kf = st["kfs"]
    mu = torch.tensor(np.stack([k["mu"] for k in kf]), dtype=torch.float64, device=DEV)
    U = torch.tensor(np.concatenate([k["U"] for k in kf]), dtype=torch.float64, device=DEV)
    lam = torch.tensor(np.concatenate([k["lam"] for k in kf]), dtype=torch.float64, device=DEV)
    owner = torch.tensor(np.concatenate([[i] * len(k["lam"]) for i, k in enumerate(kf)]).astype(np.int64), device=DEV)
    s2 = torch.tensor([k["s2"] for k in kf], dtype=torch.float64, device=DEV)
    logdet = torch.tensor([k["logdet"] for k in kf], dtype=torch.float64, device=DEV)
    if s2c is not None:
        lam = lam.clamp_min(s2c * 1.0001)
        s2 = torch.full_like(s2, s2c)
        logdet = torch.zeros_like(logdet).index_add_(0, owner, lam.log()) + torch.tensor(
            [st["k"] - len(k["lam"]) for k in kf], dtype=torch.float64, device=DEV) * np.log(s2c)
    umu = (U * mu[owner]).sum(1)
    maha, bits = [], []
    for i in range(0, len(P), chunk):
        X = torch.tensor(P[i:i + chunk, :-1], dtype=torch.float64, device=DEV)
        c = X @ U.T - umu
        quad = torch.zeros(len(X), len(kf), dtype=torch.float64, device=DEV).index_add_(1, owner, c * c / lam)
        csq = torch.zeros(len(X), len(kf), dtype=torch.float64, device=DEV).index_add_(1, owner, c * c)
        d2 = (X * X).sum(1, keepdim=True) - 2 * X @ mu.T + (mu * mu).sum(1)
        m = quad + (d2 - csq).clamp_min(0) / s2
        maha.append(m.cpu().numpy()); bits.append((0.5 * (m + logdet) / LN2).cpu().numpy())
    lab = np.array([k["label"] for k in kf])
    share = -np.log2(np.array([k["n"] for k in kf]) / np.maximum(st["per_label"][lab], 1))
    e = P[:, -1].astype(np.float64) * (st["d_off"] > 0)  # kfmem charges nothing when no dimension is dropped
    off = 0.5 * (e / st["s2_off"] + st["d_off"] * np.log(st["s2_off"])) / LN2
    T = dict(maha=np.concatenate(maha), bits=np.concatenate(bits), share=share, lab=lab, off=off,
             off_maha=e / st["s2_off"], cmean=np.array([k["cmean"] for k in kf]), csd=np.array([k["csd"] for k in kf]),
             logdet=logdet.cpu().numpy(), dof=st["k"])
    if s2k is not None and st["d_off"] > 0:
        T["maha"] = T["maha"] + e[:, None] / s2k
        T["bits"] = T["bits"] + 0.5 * (e[:, None] / s2k + st["d_off"] * np.log(s2k)) / LN2
        T["logdet"] = T["logdet"] + st["d_off"] * np.log(s2k)
        T.update(off=np.zeros(len(e)), off_maha=np.zeros(len(e)), dof=st["k"] + st["d_off"])
    return T


def class_view(T, seen):
    """S (minus bits per class, -inf unseen) and, per row and class, the index of the class's cheapest keyframe."""
    n = len(T["bits"])
    cost = T["bits"] + T["share"]
    S = np.full((n, 80), -np.inf)
    best = np.full((n, 80), -1)
    for c in seen:
        j = np.where(T["lab"] == c)[0]
        if len(j):
            a = cost[:, j].argmin(1)
            best[:, c] = j[a]
            S[:, c] = -(cost[np.arange(n), j[a]] + T["off"])
    return S, best


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------
def auroc(pos, neg):
    """P(score of a known row > score of an unknown row), ties counted half (Mann-Whitney)."""
    v = np.concatenate([pos, neg])
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v)); r[order] = np.arange(1, len(v) + 1)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]  # average ranks for ties
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def novelties(S, T, best, Nv, cal_stats, seen, gate_off):
    """Every novelty score (higher = more known) for rows with class scores S."""
    n = len(S)
    lab = S.argmax(1)
    top = S[np.arange(n), lab]
    Ss = np.sort(S[:, seen], 1)
    kb = best[np.arange(n), lab]
    m_in = T["maha"][np.arange(n), kb]
    out = {"raw": top, "margin": top - Ss[:, -2] if Ss.shape[1] > 1 else top}
    med, sd = cal_stats
    out["norm"] = (top - med[lab]) / sd[lab]
    z_in = -(T["bits"][np.arange(n), kb] - T["cmean"][kb]) / T["csd"][kb]
    out["gate"] = np.minimum(z_in, -(T["off"] - gate_off[0]) / gate_off[1])
    out["maha_in"] = -(m_in - T["dof"]) / np.sqrt(2 * T["dof"])
    out["maha_all"] = -((m_in + T["off_maha"]) - 768) / np.sqrt(2 * 768)
    # class-agnostic: the most typical seen keyframe, whatever its class
    seen_k = np.isin(T["lab"], seen)
    out["maha_any"] = -(T["maha"][:, seen_k].min(1) + T["off_maha"] - 768) / np.sqrt(2 * 768)
    if Nv is not None:
        out["null"] = top - Nv
    return lab, out


def class_min(cost, lab, seen):
    """Label of each row: the seen class owning its cheapest keyframe under a per-row, per-keyframe cost."""
    c = np.where(np.isin(lab, seen)[None, :], cost, np.inf)
    return lab[c.argmin(1)]


def task_offsets(S, y, t, grid=np.arange(-150.0, 151.0, 5.0)):
    """Offsets in bits for the classes of tasks 2..t+1 (task 1 fixed at 0), chosen by coordinate search on calibration
    rows for the best mean over tasks of per-task accuracy. Two passes over the tasks."""
    off = np.zeros(4)
    g = y // 20
    def score(o):
        p = (S + o[np.arange(80) // 20]).argmax(1)
        return np.mean([(p[g == j] == y[g == j]).mean() for j in range(t + 1) if (g == j).any()])
    for _ in range(2):
        for j in range(1, t + 1):
            best = max(grid, key=lambda v: score(np.where(np.arange(4) == j, v, off)))
            off[j] = best
    return off


def kf_key(k):
    """Identity of a frozen keyframe across state files (its record never changes)."""
    return k["label"], k["mu"].tobytes()


def class_stats(S, y, known, seen):
    """Per-class median and scaled MAD of the own-class score on calibration crops (pooled below 10 crops)."""
    own = S[known, y[known]]
    rob = lambda v: (np.median(v), max(1.4826 * np.median(np.abs(v - np.median(v))), 1e-3))
    med, sd = np.zeros(80), np.ones(80)
    pooled = rob(own)
    for c in seen:
        v = own[y[known] == c]
        med[c], sd[c] = rob(v) if len(v) >= 10 else pooled
    return med, sd


def run_variant(variant, tasks, calset, testset, pca, run_dir):
    """Learn the 4 tasks with kfmem and score calibration and test crops after each; returns metric rows."""
    sp = make_space(variant, pca, tasks[0])
    wd = os.path.join(run_dir, variant)
    m = KF.KeyframeMemory(sp, wd, seed=SEED, null=True, q=Q, shrink=SHRINK)
    s2k_cache, s2c = {}, None
    Xc, yc, cc = calset
    Xt, yt, ct = testset
    Pc, Pt = KF.project(Xc, sp), KF.project(Xt, sp)
    gt = group_of(yt, ct)
    rows = []
    for t, (X, y) in enumerate(tasks):
        t0 = time.time()
        m.learn(t, X, y)
        sec = time.time() - t0
        seen = list(m.seen)
        st = read_state(m.state)
        Tt, Tc = terms(st, Pt), terms(st, Pc)
        St, bt = class_view(Tt, seen)
        Sc, bc = class_view(Tc, seen)
        # section: per-keyframe variance of the dropped part, from the task's own rows; frozen with its keyframe (every
        # class has all its keyframes from its own task, so the rows of task t fix the variances of task t's keyframes)
        P = KF.project(X, sp)
        Tx = terms(st, P)
        cost = Tx["bits"] + Tx["share"]
        for c in np.unique(y):
            j = np.where(Tx["lab"] == c)[0]
            rc = np.where(y == c)[0]
            a = j[cost[np.ix_(rc, j)].argmin(1)]
            for k in j:
                e = P[rc[a == k], -1].astype(np.float64)
                s2k_cache[kf_key(st["kfs"][k])] = (e.sum() / max(st["d_off"], 1) + SHRINK * st["s2_off"]) / (len(e) + SHRINK)
        s2k = np.array([s2k_cache[kf_key(k)] for k in st["kfs"]])
        Tt_k, Tc_k = terms(st, Pt, s2k), terms(st, Pc, s2k)
        St_k, bt_k = class_view(Tt_k, seen)
        Sc_k, bc_k = class_view(Tc_k, seen)
        # section: one in-space residual variance for every keyframe (HDDA common b), the member-weighted mean over the
        # task-1 keyframes, frozen after task 1 like the object space
        if s2c is None:
            n = np.array([k["n"] for k in st["kfs"]], float)
            s2c = float((n * np.array([k["s2"] for k in st["kfs"]])).sum() / n.sum())
        Tt_c, Tc_c = terms(st, Pt, s2c=s2c), terms(st, Pc, s2c=s2c)
        St_c, bt_c = class_view(Tt_c, seen)
        Sc_c, bc_c = class_view(Tc_c, seen)
        # section: the Python recomputation must match kfmem's own scores
        ref = m.scores(Xt[:2000])
        ok = np.isfinite(ref)
        assert np.allclose(St[:2000][ok], ref[ok], rtol=1e-4, atol=0.05), np.abs(St[:2000][ok] - ref[ok]).max()
        E = m.scores_ext(Xt)
        Ec = m.scores_ext(Xc)
        base = dict(variant=variant, K=K, q=Q, task=t + 1, keyframes=len(st["kfs"]), learn_sec=round(sec, 2))
        # section: closed-set accuracy of seen-class test crops, plain and with calibration offsets
        kn_t, kn_c = np.isin(yt, seen), np.isin(yc, seen)
        off = KF.fit_offsets(Sc[kn_c], yc[kn_c], seen)
        pred, pred_off = St.argmax(1), (St + off).argmax(1)
        # section: labelling without the log-det (FeCAM-style Mahalanobis), and with it scaled by a calibration-chosen
        # alpha; the dropped part is the same for every class, so it is left out of these labels
        lab_rule = lambda T, a: class_min(0.5 * (T["maha"] + a * T["logdet"]) / LN2 + T["share"], T["lab"], seen)
        cal_acc = {a: float((lab_rule(Tc, a)[kn_c] == yc[kn_c]).mean()) for a in (0.0, 0.25, 0.5, 0.75, 1.0)}
        alpha = max(cal_acc, key=cal_acc.get)
        pred_maha, pred_alpha = lab_rule(Tt, 0.0), lab_rule(Tt, alpha)
        # section: one offset in bits per task (BiC-style), chosen on calibration crops for the best mean accuracy over
        # the tasks seen so far; task 1 stays at 0
        toff = task_offsets(Sc[kn_c], yc[kn_c], t)
        pred_toff = (St + toff[np.arange(80) // 20]).argmax(1)
        toff_c = task_offsets(Sc_c[kn_c], yc[kn_c], t)
        pred_ctoff = (St_c + toff_c[np.arange(80) // 20]).argmax(1)
        for g, name in enumerate(GROUPS):
            w = kn_t & (gt == g)
            if not w.any():
                continue
            own = bt[w, yt[w]]
            r = dict(base, group=name, n=int(w.sum()), acc=float((pred[w] == yt[w]).mean()),
                     acc_caloff=float((pred_off[w] == yt[w]).mean()), acc_offk=float((St_k.argmax(1)[w] == yt[w]).mean()),
                     acc_maha=float((pred_maha[w] == yt[w]).mean()), acc_alpha=float((pred_alpha[w] == yt[w]).mean()),
                     alpha=alpha, acc_cs2=float((St_c.argmax(1)[w] == yt[w]).mean()),
                     acc_toff=float((pred_toff[w] == yt[w]).mean()), acc_cs2_toff=float((pred_ctoff[w] == yt[w]).mean()),
                     toff=" ".join(f"{v:g}" for v in toff[:t + 1]),
                     # own-class terms, in bits: excess Mahalanobis over its expectation K, log-det, share, dropped part
                     own_excess=float(np.mean(0.5 * (Tt["maha"][w, own] - K) / LN2)),
                     own_logdet=float(np.mean(0.5 * Tt["logdet"][own] / LN2)),
                     own_share=float(np.mean(Tt["share"][own])), off=float(np.mean(Tt["off"][w])))
            wrong = pred[w] != yt[w]
            if wrong.any():
                win = bt[w, pred[w]][wrong]
                own_w = own[wrong]
                idx = np.where(w)[0][wrong]
                r.update(n_wrong=int(wrong.sum()),
                         d_maha=float(np.mean(0.5 * (Tt["maha"][idx, win] - Tt["maha"][idx, own_w]) / LN2)),
                         d_logdet=float(np.mean(0.5 * (Tt["logdet"][win] - Tt["logdet"][own_w]) / LN2)),
                         d_share=float(np.mean(Tt["share"][win] - Tt["share"][own_w])),
                         wrong_to_new=float(np.mean(pred[w][wrong] // 20 == t)) if t else None)
            rows.append(r)
        # section: unknown rule, known = seen-class test crops, unknown = later-task test crops
        if t < 3:
            unk = ~kn_t
            gate_off = m.off_stats()
            _, nv_t = novelties(St, Tt, bt, E["N"], class_stats(Sc, yc, kn_c, seen), seen, gate_off)
            _, nv_c = novelties(Sc, Tc, bc, Ec["N"], class_stats(Sc, yc, kn_c, seen), seen, gate_off)
            _, kt = novelties(St_k, Tt_k, bt_k, None, class_stats(Sc_k, yc, kn_c, seen), seen, gate_off)
            _, kc = novelties(Sc_k, Tc_k, bc_k, None, class_stats(Sc_k, yc, kn_c, seen), seen, gate_off)
            for nov in ("raw", "margin", "norm", "maha_in", "maha_any"):
                nv_t[nov + "_offk"], nv_c[nov + "_offk"] = kt[nov], kc[nov]
            _, ct_ = novelties(St_c, Tt_c, bt_c, None, class_stats(Sc_c, yc, kn_c, seen), seen, gate_off)
            _, cc_ = novelties(Sc_c, Tc_c, bc_c, None, class_stats(Sc_c, yc, kn_c, seen), seen, gate_off)
            for nov in ("raw", "maha_any"):
                nv_t[nov + "_cs2"], nv_c[nov + "_cs2"] = ct_[nov], cc_[nov]
            # hybrid: the label from the shared dropped-part scores, the novelty from the per-keyframe score of that label
            nv_t["hyb_offk"] = St_k[np.arange(len(St)), St.argmax(1)]
            nv_c["hyb_offk"] = Sc_k[np.arange(len(Sc)), Sc.argmax(1)]
            for nov, v in nv_t.items():
                tau = np.quantile(nv_c[nov][kn_c], 0.05)  # rule (a): keep 95% of calibration known crops
                r = dict(base, group="unknown", novelty=nov, auroc=auroc(v[kn_t], v[unk]),
                         flagged_unknown=float((v[unk] < tau).mean()), kept_known=float((v[kn_t] >= tau).mean()))
                for g, name in enumerate(GROUPS):
                    w = kn_t & (gt == g)
                    if w.any():
                        r[f"kept {name}"] = float((v[w] >= tau).mean())
                rows.append(r)
        print(f"[{variant} K={K}] task {t + 1}: {len(st['kfs'])} keyframes, {sec:.1f} s", flush=True)
    return rows


def baselines(tasks, calset, testset):
    """NCM and SLDA on the same crops: accuracy by group and unknown AUROC of the plain max score."""
    rows = []
    Xc, yc, _ = calset
    Xt, yt, ct = testset
    gt = group_of(yt, ct)
    for m in (M.NCM(), M.SLDA()):
        for t, (X, y) in enumerate(tasks):
            m.learn(t, X, y)
            m.tune(Xc[np.isin(yc, m.seen)], yc[np.isin(yc, m.seen)])
            S = m.scores(Xt)
            kn = np.isin(yt, m.seen)
            for g, name in enumerate(GROUPS):
                w = kn & (gt == g)
                if w.any():
                    rows.append(dict(variant=m.name, task=t + 1, group=name, n=int(w.sum()), acc=float((S.argmax(1)[w] == yt[w]).mean())))
            if t < 3:
                Sc = m.scores(Xc[np.isin(yc, m.seen)])
                top, topc = S.max(1), Sc.max(1)
                tau = np.quantile(topc, 0.05)
                r = dict(variant=m.name, task=t + 1, group="unknown", novelty="raw", auroc=auroc(top[kn], top[~kn]),
                         flagged_unknown=float((top[~kn] < tau).mean()), kept_known=float((top[kn] >= tau).mean()))
                for g, name in enumerate(GROUPS):
                    w = kn & (gt == g)
                    if w.any():
                        r[f"kept {name}"] = float((top[w] >= tau).mean())
                rows.append(r)
    return rows


if __name__ == "__main__":
    tasks, calset, testset, pca = load()
    print("train rows per task", [len(y) for _, y in tasks], "cal", len(calset[1]), "test", len(testset[1]), "pca", len(pca))
    run_dir = runlog.start_run(f"mini_owod_K{K}_q{Q:g}_k{SHRINK:g}", dict(K=K, variants=VARIANTS, r=16, growth="dl", q=Q, z=3, shrink=SHRINK,
                                                       pool=40), SEED)
    rows = baselines(tasks, calset, testset)
    for v in VARIANTS:
        rows += run_variant(v, tasks, calset, testset, pca, run_dir)
        runlog.write_metrics(run_dir, rows)
    print("->", run_dir)
