"""Plain nearest-class-mean (NCM) baseline on the same cached SAM proposals and DINO features as the keyframe detector.

train      stream running class means + counts over task training features (background included), task by task, as
           src/manifold/tasks.rs: kinds train_gt / train_bg / train_pos / train_hneg (empty pos / hneg fine), calibration
           images (id % 10 == 1) never learned, test images (id % 5 == 0) rejected, foreground labels must be the task's
           new classes 20t..20t+19 (else error), classes with no rows are simply missing. Rows are RMS-normalized
           (cd.normalize, as the keyframe memory). One file per task, OUT_DIR/ncm_incN.bin, never overwritten.
calibrate  on the CURRENT calibration proposals only (Split("cal"), never test): d_obj = Euclidean distance to the nearest
           known-object mean, d_bg = distance to the background mean, margin = d_bg - d_obj.
             scale s = T / std(margin) over all calibration proposals, T = 30 = the sigmoid temperature of the shared
             pipeline (coco_detect.PIPE). One positive factor, so the nearest-mean order is unchanged; it puts
             "objectness margin" (saved = s * margin, > 0 = closer to an object than to background) and "novelty"
             (bo = s * d_obj) on the units the shared postprocess expects.
             t_nov = p-th percentile of bo over matching known calibration boxes. Default tuning uses the same
             hidden-class folds, percentile, area and ranking grid as the keyframe detector, at K = 10.
             Optional --p fixes the percentile and uses full area and SAM rank for a simple fixed control.
export     open_world.export uses the NCM scores with identical SAM suppression, caps and test coverage checks.
           Output: COCO results, category 1..80 known, 81 unknown, for owod_eval.py --data.

Run with KF_DATA pointing at the current task's owod.py data:
  python scripts/owod_ncm.py train OUT_DIR T1_FEATS [T2_FEATS ..]
  python scripts/owod_ncm.py calibrate OUT_DIR/ncm_incN.bin CAL.json [--p 90]
  python scripts/owod_ncm.py export CAL.json DETS.json [--images N]
  python scripts/owod_eval.py ROOT TASK DETS.json --data $KF_DATA [--images N]
"""
import argparse, hashlib, json, os, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coco_detect as cd, coco_feats as cf, open_world as ow

KINDS = ("train_gt", "train_bg", "train_pos", "train_hneg")  # as tasks.rs
BG, MAGIC, CHUNK = cd.BG, b"NCM1", 8192


def read_tsv(path):
    return np.loadtxt(path, delimiter="\t", ndmin=2) if os.path.getsize(path) else np.empty((0, 6))


def check_task(d, t):
    """Validate task t's (0-based) rows as tasks.rs load_task does; {kind: (rows, keep mask, D)} with D = feature width."""
    out, dim = {}, None
    for k in KINDS:
        rows = read_tsv(os.path.join(d, k + ".tsv"))
        size = os.path.getsize(os.path.join(d, k + ".f32"))
        lab = rows[:, 5].astype(int)
        if (lab != rows[:, 5]).any() or (rows[:, 0] != rows[:, 0].astype(int)).any():
            raise ValueError(f"{d}/{k}: non-integer label or image id")
        bad = (lab != BG) & ~((lab >= 20 * t) & (lab < 20 * t + 20))
        if bad.any():
            raise ValueError(f"{d}/{k}: label {lab[bad][0]} is not a new class of task {t + 1} ({20 * t}..{20 * t + 20})")
        ids = rows[:, 0].astype(int)
        if (ids % 5 == 0).any():
            raise ValueError(f"{d}/{k}: test image {ids[ids % 5 == 0][0]} in training features")
        if len(rows):
            if size % (4 * len(rows)):
                raise ValueError(f"{d}/{k}: .f32 and .tsv disagree")
            w = size // (4 * len(rows))
            if dim not in (None, w):
                raise ValueError(f"{d}: feature dimension differs between files ({dim} vs {w})")
            dim = w
        elif size:
            raise ValueError(f"{d}/{k}: .f32 and .tsv disagree")
        out[k] = (rows, ids % 10 != 1)
    if not any((r[:, 5] != BG)[keep].any() for r, keep in out.values()):
        raise ValueError(f"{d}: task {t + 1} has no foreground training rows")
    if t == 0 and not any((r[:, 5] == BG)[keep].any() for r, keep in out.values()):
        raise ValueError(f"{d}: task 1 has no background rows")
    return out, dim


def learn(state, d, kinds, dim):
    """Stream each kind's kept rows in chunks into state {label: [mean float64, count]} (running mean, no stored rows)."""
    for k, (rows, keep) in kinds.items():
        if not keep.any():
            continue
        X = np.memmap(os.path.join(d, k + ".f32"), "<f4", "r").reshape(len(rows), dim)
        idx, lab = np.flatnonzero(keep), rows[:, 5].astype(int)
        for a in range(0, len(idx), CHUNK):
            j = idx[a:a + CHUNK]
            x = cd.normalize(np.asarray(X[j]), "cpu").numpy().astype(np.float64)
            for c in np.unique(lab[j]):
                xs = x[lab[j] == c]
                mu, n = state.setdefault(int(c), [np.zeros(dim), 0])
                state[int(c)] = [mu + (xs.sum(0) - len(xs) * mu) / (n + len(xs)), n + len(xs)]


def save(state, path):
    """KFM-like NCM1 file: magic, n, D, labels int32, counts int64, means float32. Returns bytes of (means, counts)."""
    lab = sorted(state)
    D = len(state[lab[0]][0])
    parts = [np.array(lab, "<i4").tobytes(), np.array([state[c][1] for c in lab], "<i8").tobytes(),
             np.stack([state[c][0] for c in lab]).astype("<f4").tobytes()]
    with open(path, "xb") as f:  # never replaces an existing file
        f.write(MAGIC + struct.pack("<II", len(lab), D) + b"".join(parts))
    return len(parts[2]), len(parts[1])


def load(path, sha=None):
    raw = Path(path).read_bytes()
    if sha and hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{path}: sha256 differs from the calibration artifact")
    if len(raw) < 12 or raw[:4] != MAGIC:
        raise ValueError(f"{path}: not an NCM1 file")
    n, D = struct.unpack("<II", raw[4:12])
    if len(raw) != 12 + n * (4 + 8 + 4 * D):
        raise ValueError(f"{path}: size does not match its header")
    o = 12
    lab = np.frombuffer(raw, "<i4", n, o).astype(int); o += 4 * n
    cnt = np.frombuffer(raw, "<i8", n, o).astype(int); o += 8 * n
    mu = np.frombuffer(raw, "<f4", n * D, o).reshape(n, D).astype(np.float64)
    if not n or not D or (cnt <= 0).any() or not np.isfinite(mu).all() or len(np.unique(lab)) != n or ((lab < 0) | (lab > BG)).any():
        raise ValueError(f"{path}: invalid NCM means, counts or labels")
    return {"label": lab, "n": cnt, "mu": mu, "scale": 1.0}


def train(out, dirs):
    if os.path.exists(out):
        raise FileExistsError(f"{out} already exists (use a new output directory)")
    if not 1 <= len(dirs) <= 4:
        raise ValueError("need 1..4 task dirs")
    state, dim = {}, None
    for t, d in enumerate(dirs):
        kinds, w = check_task(d, t)
        if w is None or dim not in (None, w):
            raise ValueError(f"{d}: feature dimension {w} differs from earlier tasks ({dim})")
        dim = w
        learn(state, d, kinds, dim)
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, f"ncm_inc{t + 1}.bin")
        mb, cb = save(state, p)
        print(f"task {t + 1}: {sum(int(r[keep].shape[0]) for r, keep in kinds.values())} rows learned, {len(state)} labels "
              f"(counts {dict((c, v[1]) for c, v in sorted(state.items()))}) -> {p}: means {mb} B + counts {cb} B "
              f"(file {os.path.getsize(p)} B incl. labels + header)")
    return state


def dist(M, Xn):
    """(label of nearest known-object mean, its Euclidean distance, distance to the background mean) per row."""
    X = np.asarray(Xn.cpu().numpy() if hasattr(Xn, "cpu") else Xn, np.float64)
    d = np.sqrt(np.maximum((X ** 2).sum(1)[:, None] + (M["mu"] ** 2).sum(1)[None] - 2 * X @ M["mu"].T, 0))
    fg = M["label"] != BG
    if not fg.any() or fg.all():
        raise ValueError("NCM needs at least one known-class mean and a background mean")
    j = d[:, fg].argmin(1)
    return M["label"][fg][j], d[:, fg][np.arange(len(X)), j], d[:, ~fg][:, 0]


def bits(M, Xn):
    """Drop-in for Split.bits: (label, bo = s * d_obj, saved = s * (d_bg - d_obj)); s = M["scale"] (monotone)."""
    lab, d_obj, d_bg = dist(M, Xn)
    return lab, M["scale"] * d_obj, M["scale"] * (d_bg - d_obj)


def calibrate(mem, out, p=None):
    M, cal = load(mem), ow.Split("cal")
    with open(os.path.join(cf.ROOT, "annotations", "instances_val2017.json")) as f:
        task = (json.load(f).get("owod") or {}).get("task")
    if task not in (1, 2, 3, 4):
        raise ValueError(f"{cf.ROOT} is not M-OWODB data from owod.py")
    known = 20 * task
    if (M["label"][M["label"] != BG] >= known).any():
        raise ValueError(f"{mem} has classes beyond the {known} known at task {task}")
    _, d_obj, d_bg = dist(M, cal.Xn)
    sd = float((d_bg - d_obj).std())
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("calibration margins have no spread; cannot set the scale")
    s = cd.PIPE["T"] / sd
    area, rank = 1., "sam"
    if p is None:
        def scores(visible):
            keep = np.isin(M["label"], [*visible, BG])
            return bits({"label": M["label"][keep], "mu": M["mu"][keep], "scale": s}, cal.Xn)
        p, area, rank, _ = ow.tune(cal, M, known, score_known=scores)
    t_nov = ow.novelty_threshold(cal, s * d_obj, M["label"][M["label"] != BG], p)
    art = cd.make_calibration(os.path.abspath(mem), known, t_nov, p, area, rank, 10,
                              memory_sha256=hashlib.sha256(Path(mem).read_bytes()).hexdigest(), ncm_scale=s, ncm_margin_std=sd)
    with open(out, "x") as f:
        json.dump(art, f, indent=1)
    print(f"{out}: {len(cal.ids)} calibration images, {len(cal.rows)} proposals | scale {s:.6g} (T {cd.PIPE['T']} / margin std {sd:.6g}) | "
          f"t_nov {t_nov:.4f} (p{p} of known-object calibration boxes) | a_max {area} rank {rank} K 10 | known {known}")
    return art


def export(cal, out, images=None):
    art = cd.load_calibration(cal)
    miss = [k for k in ("memory_sha256", "ncm_scale") if k not in art]
    if miss:
        raise ValueError(f"{cal}: not an NCM calibration artifact (missing {miss})")
    if art["K"] != 10:
        raise ValueError("K must be 10, common to the keyframe detector")
    M = load(art["memory"], art["memory_sha256"])
    M["scale"] = art["ncm_scale"]
    print(f"thresholds: t_nov {art['t_nov']:.6g} p {art['p']} scale {art['ncm_scale']:.6g} a_max {art['a_max']} rank {art['rank']} K {art['K']} "
          f"| memory {art['memory']} ({len(M['label'])} means, {M['mu'].nbytes} B means + {M['n'].nbytes} B counts in RAM; sha256 {art['memory_sha256'][:12]}) "
          f"| images: {'all official test images' if images is None else f'PILOT first {images}'}")
    return ow.export(cal, out, images, model=M, scorer=bits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train"); a.add_argument("out"); a.add_argument("feats", nargs="+")
    a = sub.add_parser("calibrate"); a.add_argument("mem"); a.add_argument("out"); a.add_argument("--p", type=float)
    a = sub.add_parser("export"); a.add_argument("cal"); a.add_argument("out"); a.add_argument("--images", type=int)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.out, a.feats)
    elif a.cmd == "calibrate":
        calibrate(a.mem, a.out, a.p)
    else:
        export(a.cal, a.out, a.images)
