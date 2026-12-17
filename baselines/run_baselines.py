"""Run the baselines on M-OWODB from the shared cache and score them with the ORE evaluator.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

    python baselines/run_baselines.py --methods ncm,slda,knn,linear_joint,linear_ft,linear_replay \
        --tasks 4 --replay-mb 1,5,20 [--max-test-shards N --max-train-shards N] [--name pilot]

For each method and each task t: learn task t's boxes, tune on calibration boxes of the classes seen so far, choose the
unknown threshold there (detect.py), label every SAM proposal of the test images, and evaluate with
eval/owod_eval.py. Rows go to results/<run_id>/metrics.csv as each task finishes, per-class AP to per_class.csv.

With a partial cache (extraction still running, or --max-test-shards), the evaluation uses only the test images that
are in the cache; the image list used is saved in the run folder and its size is in every row.
"""

import argparse
import csv
import json
import logging
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "eval"))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import common as C  # noqa: E402
import data  # noqa: E402
import detect  # noqa: E402
import keyframe as KF  # noqa: E402
import methods as M  # noqa: E402
import noise  # noqa: E402
import objectness as O  # noqa: E402
import bytes as B  # noqa: E402
import owod_eval  # noqa: E402
import rules as R  # noqa: E402
import runlog  # noqa: E402

ALL_METHODS = ["ncm", "slda", "knn", "linear_joint", "linear_ft", "linear_replay"]


def chunked_scores(m, feat, chunk=16384, progress=None):
    """Scores of float16 cache rows, prepped and scored in chunks to bound memory."""
    chunks = range(0, len(feat), chunk)
    if progress:
        from tqdm import tqdm

        chunks = tqdm(chunks, desc=progress, unit="batch", dynamic_ncols=True)
    out = [m.scores(data.prep(feat[i : i + chunk])) for i in chunks]
    return np.concatenate(out) if out else np.zeros((0, M.N_CLASSES), np.float32)


def ext_scores(m, X):
    """Everything the threshold rules read from a method on prepped rows: {"S": scores} for the baselines, plus the gate
    z-scores, dropped-part bits and null-memory scores for the keyframe memory."""
    return m.scores_ext(X) if hasattr(m, "scores_ext") else {"S": m.scores(X)}


def chunked_ext(m, feat, chunk=16384):
    """`ext_scores` of float16 cache rows in chunks."""
    parts = [ext_scores(m, data.prep(feat[i : i + chunk])) for i in range(0, len(feat), chunk)]
    if not parts:
        return {"S": np.zeros((0, M.N_CLASSES), np.float32)}
    return {k: (np.concatenate([p[k] for p in parts]) if parts[0][k] is not None else None) for k in parts[0]}


def closed_set_acc(S, y, keep):
    """Percent of ground-truth boxes (rows where `keep`) whose arg-max class is right."""
    return float(100 * (S[keep].argmax(1) == y[keep]).mean()) if keep.any() else None


def method_factories(names, replay_mb, lr, wd, epochs, seed, device, kf=None):
    """One factory per learner (one per replay budget). Calling a factory with a tag gives a fresh, untrained copy;
    the held-out threshold rule trains extra copies. kf: settings of the keyframe memory (space, workdir, r, growth...)."""
    out = []
    lin = dict(lr=lr, wd=wd, epochs=epochs, seed=seed, device=device)
    for n in names:
        if n == "ncm":
            out.append(lambda tag="": M.NCM())
        elif n == "slda":
            out.append(lambda tag="": M.SLDA())
        elif n == "knn":
            out.append(lambda tag="": M.OneNN(device=device))
        elif n == "linear_joint":
            out.append(lambda tag="": M.LinearHead("joint", **lin))
        elif n == "linear_ft":
            out.append(lambda tag="": M.LinearHead("ft", **lin))
        elif n == "linear_replay":
            out += [
                lambda tag="", mb=mb: M.LinearHead("replay", budget_bytes=mb * 10**6, **lin)
                for mb in replay_mb
            ]
        elif n == "keyframe":
            out.append(
                lambda tag="": KF.KeyframeMemory(
                    kf["space"],
                    os.path.join(kf["workdir"], "main" + tag),
                    r=kf["r"],
                    growth=kf["growth"],
                    q=kf["q"],
                    pool=kf["pool"],
                    seed=seed,
                    null=kf.get("null", False),
                    bias=kf.get("bias", False),
                )
            )
        else:
            sys.exit(f"unknown method {n}; choose from {ALL_METHODS + ['keyframe']}")
    return out


def build_methods(names, replay_mb, lr, wd, epochs, seed, device):
    """Learner objects for the requested method names (one replay learner per budget)."""
    return [f() for f in method_factories(names, replay_mb, lr, wd, epochs, seed, device)]


def eval_image_list(imageset, test_ids, run_dir, out_name="eval_images.txt"):
    """A published image list, cut to the images present in the cache (order and duplicates kept). Returns its path,
    the number of unique images kept, and the number in the full list."""
    have = set(test_ids)
    with open(imageset) as f:
        lines = [l.strip() for l in f if l.strip()]
    kept = [i for i in lines if i in have]
    if not kept:
        raise ValueError(f"no cached images from {imageset}")
    path = os.path.join(run_dir, out_name)
    with open(path, "w") as f:
        f.write("\n".join(kept) + "\n")
    return path, len(set(kept)), len(set(lines))


def tune_linear(first_task, val, epochs, device):
    """Choose one setting on task 1 alone, before later labels can affect it."""
    X, y = first_task
    Xv, yv = data.seen_gt(val, 20)
    if not len(yv) or np.any((y < 0) | (y >= 20)):
        raise ValueError("linear tuning requires task-1 training and calibration boxes")
    return M.pick_linear_hparams(data.prep(X), y, data.prep(Xv), yv, epochs=epochs, device=device)


def replay_limits(path, tasks):
    """Read one inference budget per task from a reference keyframe run."""
    limits = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["method"].startswith("keyframe"):
                t = int(row["task"])
                size = int(row["bytes"]) + int(row.get("rule_bytes") or 0)
                if limits.setdefault(t, size) != size or size < B.count_bytes(B.linear_head_parts(20 * t)):
                    raise ValueError(f"ambiguous or insufficient replay budget at task {t}")
    if not set(range(1, tasks + 1)) <= limits.keys():
        raise ValueError("reference run lacks a replay budget for each requested task")
    return [limits[i + 1] for i in range(tasks)]


def main():
    """Learn each task, calibrate on known boxes and evaluate the shared test proposals."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--tasks", type=int, default=4, help="run tasks 1..N")
    ap.add_argument(
        "--replay-mb", default="5", help="comma-separated replay budgets in MB (10^6 bytes), head included"
    )
    ap.add_argument("--match-replay", help="reference keyframe metrics.csv for per-task replay budgets")
    ap.add_argument(
        "--fixed-alpha",
        action="store_true",
        help="predeclared ranking weights, skip calibration detection AP",
    )
    ap.add_argument(
        "--accept",
        type=float,
        default=0.95,
        help="share of calibration known boxes kept known by the unknown threshold",
    )
    ap.add_argument("--nms", type=float, default=0.5, help="class-wise NMS IoU; 1 disables")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--test-list", default="all_task_test", help="image list in eval/splits/ore_m_owodb")
    ap.add_argument(
        "--require-full-test",
        action="store_true",
        help="fail on a partial test cache and show scoring progress",
    )
    ap.add_argument(
        "--dedupe", action="store_true", help="count each test image once (see docs/eval_protocol.md)"
    )
    ap.add_argument(
        "--max-test-shards", type=int, default=None, help="smoke runs: read only test shards numbered below N"
    )
    ap.add_argument(
        "--max-train-shards",
        type=int,
        default=None,
        help="smoke runs: read only this many shards per training queue",
    )
    ap.add_argument(
        "--objectness",
        default="none",
        choices=("none",) + O.KINDS,
        help="class-agnostic filter applied to proposals before the known/unknown rule (baselines/objectness.py)",
    )
    ap.add_argument(
        "--obj-keep",
        type=float,
        default=0.9,
        help="share of calibration seen-class object proposals the filter keeps",
    )
    ap.add_argument(
        "--obj-train-shards", type=int, default=60, help="task-1 training shards used to fit the filter"
    )
    ap.add_argument(
        "--obj-alpha",
        default="0",
        help="comma-separated weights of objectness in the confidence (0 = cut only); "
        "each is also evaluated on calibration images (cal_known_map50) so the choice is made there",
    )
    ap.add_argument(
        "--train-shards",
        default=None,
        help="JSON {queue: [shard numbers]} to learn from exactly those shards (e.g. train_shards.json of an earlier run)",
    )
    ap.add_argument(
        "--test-source",
        default=None,
        choices=(None, "voc07", "coco"),
        help="evaluate only the test images from this source (the VOC check uses voc07)",
    )
    ap.add_argument(
        "--threshold",
        default="share",
        choices=("share", "heldout"),
        help="unknown threshold: share = keep --accept of calibration known boxes; heldout = learn that share by "
        "hiding a quarter of the seen classes from extra copies of each method (docs/baselines.md)",
    )
    ap.add_argument("--heldout-folds", type=int, default=4)
    ap.add_argument(
        "--rules",
        default=None,
        help="comma-separated threshold rules from baselines/rules.py, or 'all'; every rule is evaluated from "
        "the same learned method, one row per rule (overrides --threshold and --accept)",
    )
    ap.add_argument(
        "--kf-K", type=int, default=64, help="keyframe memory: object-space dimension (768 = no projection)"
    )
    ap.add_argument("--kf-r", type=int, default=16, help="keyframe memory: directions per keyframe")
    ap.add_argument(
        "--kf-growth",
        default="dl",
        choices=("dl", "one", "gate"),
        help="keyframe memory: how keyframes are created",
    )
    ap.add_argument(
        "--kf-q",
        type=float,
        default=16.0,
        help="keyframe memory: bits per stored number in description length",
    )
    ap.add_argument(
        "--kf-pool",
        type=int,
        default=40,
        help="keyframe memory: pool size that triggers the description-length test",
    )
    ap.add_argument(
        "--kf-bias",
        nargs="?",
        const="pseudo",
        default=None,
        choices=("pseudo", "cal"),
        help="keyframe memory: per-class offsets refit after each task, on pseudo-examples drawn from the "
        "keyframes (pseudo, the default when the flag has no value) or on calibration boxes of seen classes (cal)",
    )
    ap.add_argument(
        "--kf-space-rows", type=int, default=200000, help="proposal rows sampled to fit the object space"
    )
    ap.add_argument(
        "--label-noise",
        type=float,
        default=0.0,
        help="share of each task's learning boxes that are mislabelled or dropped (baselines/noise.py); "
        "test, calibration and proposals stay clean",
    )
    ap.add_argument(
        "--noise-kind",
        default="uniform",
        choices=noise.KINDS,
        help="uniform: any other class of the task; nearest: the closest other class by class mean; missing: dropped",
    )
    ap.add_argument("--noise-seed", type=int, default=None, help="seed of the noise draw (default: --seed)")
    ap.add_argument("--name", default="baselines")
    a = ap.parse_args()
    if not 0 <= a.label_noise < 1:
        ap.error("--label-noise must be in [0, 1)")

    names = a.methods.split(",")
    replay_mb = [float(v) for v in a.replay_mb.split(",")]
    limits = replay_limits(a.match_replay, a.tasks) if a.match_replay else None
    if limits:
        replay_mb = [limits[0] / 1e6]
    run_dir = runlog.start_run(a.name, dict(vars(a), data_root=C.KF_ROOT), a.seed)
    log = logging.getLogger("baselines")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(os.path.join(run_dir, "run.log")), logging.StreamHandler(sys.stdout)):
        log.addHandler(h)
    eval_log = logging.getLogger("owod_eval")
    eval_log.addHandler(logging.FileHandler(os.path.join(run_dir, "eval.log")))
    eval_log.setLevel(logging.INFO)
    eval_log.propagate = False

    # --- data ---------------------------------------------------------------------------------------------------
    t0 = time.time()
    roles = data.load_roles()
    val = data.read_queue("q1_val", "G")
    test_p = data.read_queue("q0_test", "P", max_shards=a.max_test_shards)
    test_g = data.read_queue("q0_test", "G", max_shards=a.max_test_shards)
    if a.test_source:
        # e.g. the VOC check: keep only test images from one source (the eval list is cut to them below)
        src = data.load_sources()
        test_p, test_g = (
            data.subset(
                d,
                np.fromiter(
                    (src.get(i, "").startswith(a.test_source) for i in d["image_id"]),
                    bool,
                    len(d["image_id"]),
                ),
            )
            for d in (test_p, test_g)
        )
    # training shards: a pinned list (--train-shards) or every finished one; the list used is saved for reruns
    train_queues = sorted(set(data.TASK_QUEUE[: a.tasks]))
    pinned = None
    if a.train_shards:
        with open(a.train_shards) as f:
            pinned = json.load(f)
    used = {
        q: [
            k
            for k in (pinned[q] if pinned else data.done_shards(os.path.join(C.CACHE, q)))
            if a.max_train_shards is None or k < a.max_train_shards
        ]
        for q in train_queues
    }
    with open(os.path.join(run_dir, "train_shards.json"), "w") as f:
        json.dump(used, f)
    train_gt = {q: data.read_queue(q, "G", shards=used[q]) for q in train_queues}
    sets = [data.learning_set(train_gt[data.TASK_QUEUE[t]], roles, t) for t in range(a.tasks)]
    # An image with GT but zero SAM boxes must still count against recall.
    cached = set(test_p["image_id"]) | set(test_g["image_id"])
    imageset, n_eval_images, n_list_images = eval_image_list(
        os.path.join(C.SPLITS, a.test_list + ".txt"), cached, run_dir
    )
    if a.require_full_test and n_eval_images != n_list_images:
        sys.exit(f"Incomplete test coverage: {n_eval_images}/{n_list_images} unique images")
    with open(imageset) as f:
        included = set(f.read().split())
    if included != cached:
        test_p, test_g = (data.subset(d, np.isin(d["image_id"], list(included))) for d in (test_p, test_g))
    noise_info = []
    if a.label_noise > 0:
        ns = a.seed if a.noise_seed is None else a.noise_seed
        for t, (X, y) in enumerate(sets):
            X, y, info = noise.corrupt_labels(
                X, y, data.task_classes(t), a.label_noise, a.noise_kind, ns * 1000 + t
            )
            sets[t] = (X, y)
            noise_info.append(info)
        np.savez(
            os.path.join(run_dir, "label_noise_index.npz"),
            **{f"task{t + 1}": i["index"] for t, i in enumerate(noise_info)},
        )
        with open(os.path.join(run_dir, "label_noise.json"), "w") as f:
            json.dump([{k: v for k, v in i.items() if k != "index"} for i in noise_info], f, indent=1)
    log.info(
        f"loaded in {time.time() - t0:.0f}s: {len(test_p['image_id'])} test proposals, {n_eval_images}/{n_list_images} "
        f"test images, {len(val['image_id'])} calibration boxes, learning boxes per task {[len(s[1]) for s in sets]}"
        + (
            f", label noise {a.label_noise:g} ({a.noise_kind}): {[i['corrupted'] for i in noise_info]} boxes per task"
            if noise_info
            else ""
        )
    )
    for t, (X, y) in enumerate(sets):
        if len(y) == 0:
            sys.exit(f"task {t + 1} has no learning boxes in the cache yet")

    lr, wd = 1e-3, 1e-4
    if any(n.startswith("linear") for n in names):
        lr, wd, acc = tune_linear(sets[0], val, a.epochs, a.device)
        log.info(
            f"linear head chosen on calibration boxes: lr {lr:g}, weight decay {wd:g} (calibration accuracy {100 * acc:.1f}%)"
        )

    # --- keyframe memory: fit the shared object space once, on unlabelled task-1 training proposals ------------------
    kf = None
    if "keyframe" in names:
        t1 = time.time()
        trP = data.read_queue("q2_t1", "P", shards=used["q2_t1"])
        rows_ok = KF.space_rows(trP, roles)
        space = KF.fit_object_space(
            data.prep(trP["feat"][rows_ok]), a.kf_K, max_rows=a.kf_space_rows, seed=a.seed
        )
        del trP
        kf_dir = os.path.join(run_dir, "kf")
        os.makedirs(kf_dir, exist_ok=True)
        KF.save_space(os.path.join(kf_dir, "object_space.npz"), space)
        rule_list = R.ALL_RULES if a.rules == "all" else (a.rules.split(",") if a.rules else [])
        kf = {
            "space": space,
            "workdir": kf_dir,
            "r": a.kf_r,
            "growth": a.kf_growth,
            "q": a.kf_q,
            "pool": a.kf_pool,
            "null": any(r.startswith("null:") for r in rule_list),
            "bias": a.kf_bias or False,
        }
        log.info(
            f"object space K={a.kf_K} fit on {space['fit_rows']} of {int(rows_ok.sum())} task-1 training proposals in "
            f"{time.time() - t1:.0f}s (dropped variance per dim {space['s2_off']:.4f})"
        )

    # --- optional objectness filter: fit once on task-1 training proposals, threshold per task on calibration ---------
    obj_test, obj_cal, cal_p = None, None, None
    if a.objectness != "none":
        t1 = time.time()
        sizes = data.load_sizes()
        # the filter is fit on the first --obj-train-shards of the task-1 training shards this run learns from
        obj_shards = used["q2_t1"][: a.obj_train_shards]
        trP = data.read_queue("q2_t1", "P", shards=obj_shards)
        trG = data.read_queue("q2_t1", "G", shards=obj_shards)
        filt = O.Objectness(a.objectness).fit(trP, O.best_overlaps(trP, trG, 20)[0] >= 0.5, sizes, data.prep)
        if filt.model is not None:
            np.savez(
                os.path.join(run_dir, "objectness.npz"),
                mu=filt.model.mu,
                sd=filt.model.sd,
                w=filt.model.w,
                b=filt.model.b,
            )
        del trP, trG
        if not a.fixed_alpha or a.obj_keep < 1:
            cal_p = data.read_queue("q1_val", "P")
            obj_cal = filt.score(cal_p, sizes, data.prep)
        obj_test = filt.score(test_p, sizes, data.prep)
        log.info(f"objectness filter '{a.objectness}' fit and applied in {time.time() - t1:.0f}s")
    obj_thr = {}
    alphas = [float(v) for v in a.obj_alpha.split(",")] if obj_test is not None else [0.0]
    ann_dir = os.path.join(C.INDEX, "eval", "Annotations")
    cal_imageset = None
    if obj_test is not None:
        # calibration images get evaluated too, so the objectness weight can be chosen without looking at test results
        if not a.fixed_alpha:
            cal_imageset, n_cal_images, _ = eval_image_list(
                os.path.join(C.SPLITS, "all_task_val.txt"), cal_p["image_id"], run_dir, "cal_images.txt"
            )
            obj_cal_p = filt.prob(obj_cal)
        obj_test_p = filt.prob(obj_test)

    def proposal_masks(t):
        """Test and calibration proposals that pass the objectness filter after task t (all of them without a filter)."""
        if obj_test is None:
            return np.ones(len(test_p["image_id"]), bool), None, None
        if a.obj_keep >= 1:
            return (
                np.ones(len(obj_test), bool),
                np.ones(len(obj_cal), bool) if obj_cal is not None else None,
                -np.inf,
            )
        if t not in obj_thr:
            seen_obj = O.best_overlaps(cal_p, val, 20 * (t + 1))[0] >= 0.5
            obj_thr[t] = O.keep_threshold(obj_cal, seen_obj, a.obj_keep)
        return obj_test >= obj_thr[t], obj_cal >= obj_thr[t], obj_thr[t]

    # --- learn and evaluate ----------------------------------------------------------------------------------------
    rule_list = R.ALL_RULES if a.rules == "all" else (a.rules.split(",") if a.rules else [])
    for r in rule_list:
        R.parse(r)
    rows, per_class = [], []
    fold_of = detect.heldout_folds(n_tasks=4, folds=a.heldout_folds, seed=a.seed)
    for factory in method_factories(names, replay_mb, lr, wd, a.epochs, a.seed, a.device, kf):
        m = factory()
        # rule (b): extra copies, each never shown the classes of one fold, learned task by task like the main copy
        folds = (
            [factory(f"_fold{f}") for f in range(a.heldout_folds)]
            if a.threshold == "heldout" or rule_list
            else []
        )
        for t in range(a.tasks):
            X, y = sets[t]
            if limits and getattr(m, "mode", None) == "replay":
                m.name = "linear_replay_matched"
                for head in [m] + folds:
                    head.budget = limits[t]
            t1 = time.time()
            m.learn(t, data.prep(X), y)
            learn_sec = time.time() - t1
            n_seen = 20 * (t + 1)
            Xv, yv = data.seen_gt(val, n_seen)
            Xv = data.prep(Xv)
            m.tune(Xv, yv)
            # section: fold copies learn the task without their hidden classes (rule b, and the rules' fold proxy)
            fold_data = []
            for f, fm in enumerate(folds):
                vis = fold_of[y] != f
                if vis.any():
                    fm.learn(t, data.prep(X[vis]), y[vis])
                hid = fold_of[yv] == f
                if not fm.seen or not hid.any() or hid.all():
                    fold_data.append(None)
                    continue
                fm.tune(Xv[~hid], yv[~hid])
                fold_data.append(
                    (ext_scores(fm, Xv) if rule_list else {"S": fm.scores(Xv)}, hid, list(fm.seen), fm)
                )
            ext_v = ext_scores(m, Xv) if rule_list else {"S": m.scores(Xv)}
            Sv = ext_v["S"]
            keep, keep_cal, thr = proposal_masks(t)
            progress = f"{m.name} task {t + 1}/{a.tasks}" if a.require_full_test else None
            score_rows = (
                chunked_ext
                if rule_list
                else (lambda mm, ff: {"S": chunked_scores(mm, ff, progress=progress)})
            )
            E = score_rows(m, test_p["feat"][keep])
            E_cal = score_rows(m, cal_p["feat"][keep_cal]) if cal_imageset else None
            Sg = chunked_scores(m, test_g["feat"])
            gy, gd = test_g["label"], test_g["difficult"] == 0

            # section: one thresholder per rule: labels and novelty margins (unknown below 0) for test and calibration
            ths = []
            if rule_list:
                is_mem = isinstance(m, KF.KeyframeMemory)
                fd = [d for d in fold_data if d is not None]
                for rule in R.rules_for(rule_list, is_mem):
                    fr = R.choose(rule, ext_v, yv, list(m.seen), fd, m if is_mem else None)
                    rb = (
                        R.extra_floats(rule, n_seen, m.info["keyframes"] if is_mem and m.info else 0)
                        * B.FLOAT_BYTES
                    )
                    if rule.startswith("null:"):
                        rb += B.count_bytes(m.null_parts())
                    lab, nv = R.apply(fr, E, m.seen)
                    labc, nvc = R.apply(fr, E_cal, m.seen) if E_cal else (None, None)
                    ths.append(
                        {
                            "rule": rule,
                            "accept": fr["share"],
                            "tau": fr["tau"],
                            "scale": fr["scale"],
                            "lab": lab,
                            "nv": nv,
                            "labc": labc,
                            "nvc": nvc,
                            "shares": None,
                            "rule_bytes": rb,
                            "fold": {k: fr[k] for k in ("fold_ba", "fold_kept", "fold_flagged")},
                        }
                    )
            else:
                accept, shares = a.accept, None
                if folds:
                    shares = [
                        None if d is None else detect.heldout_share(d[0]["S"].max(1), d[1]) for d in fold_data
                    ]
                    accept = detect.choose_accept_heldout(shares)
                tau, scale = detect.choose_threshold(Sv.max(1), accept)
                S, Sc = E["S"], (E_cal["S"] if E_cal else None)
                ths.append(
                    {
                        "rule": a.threshold,
                        "accept": accept,
                        "tau": tau,
                        "scale": scale,
                        "lab": S.argmax(1),
                        "nv": S.max(1) - tau,
                        "labc": Sc.argmax(1) if Sc is not None else None,
                        "nvc": Sc.max(1) - tau if Sc is not None else None,
                        "shares": shares,
                        "rule_bytes": 0,
                        "fold": {},
                    }
                )
            del E, E_cal

            # section: evaluate every rule at every objectness weight, on test and on calibration images
            for th in ths:
                for alpha in alphas:
                    if progress:
                        log.info(f"{progress}  NMS and ORE evaluation  alpha={alpha}")
                    dets = detect.make_detections_nv(
                        test_p["image_id"][keep],
                        test_p["box"][keep],
                        th["lab"],
                        th["nv"],
                        th["scale"],
                        a.nms,
                        obj=obj_test_p[keep] if obj_test is not None else None,
                        alpha=alpha,
                    )
                    res = owod_eval.evaluate_owod(dets, t, ann_dir, imageset, dedupe=a.dedupe, log=eval_log)
                    cal = {}
                    if cal_imageset:
                        dc = detect.make_detections_nv(
                            cal_p["image_id"][keep_cal],
                            cal_p["box"][keep_cal],
                            th["labc"],
                            th["nvc"],
                            th["scale"],
                            a.nms,
                            obj=obj_cal_p[keep_cal],
                            alpha=alpha,
                        )
                        rc = owod_eval.evaluate_owod(dc, t, ann_dir, cal_imageset, log=eval_log)
                        cal = {"cal_known_map50": rc["known_map50"], "cal_images": n_cal_images}
                    shares = th["shares"]
                    row = {
                        "method": m.name,
                        "task": t + 1,
                        "n_known": n_seen,
                        "learn_boxes": len(y),
                        "seed": a.seed,
                        "kf_q": getattr(m, "q", None),
                        "replay_budget": getattr(m, "budget", None),
                        "scale": th["scale"],
                        "learn_sec": round(learn_sec, 2),
                        "label_noise": a.label_noise,
                        "noise_kind": a.noise_kind if noise_info else "none",
                        "noise_rows": noise_info[t]["corrupted"] if noise_info else 0,
                        "bytes": B.count_bytes(m.parts()),
                        "bytes_with_deltas": B.count_bytes(m.parts_with_deltas())
                        if hasattr(m, "parts_with_deltas")
                        else None,
                        "n_keyframes": m.info["keyframes"] if getattr(m, "info", None) else None,
                        "tau": th["tau"],
                        "threshold_rule": th["rule"],
                        "accept": th["accept"],
                        "heldout_shares": json.dumps([None if v is None else round(v, 4) for v in shares])
                        if shares
                        else None,
                        "rule_bytes": th["rule_bytes"],
                        "cal_fold_ba": th["fold"].get("fold_ba"),
                        "cal_fold_kept": th["fold"].get("fold_kept"),
                        "cal_fold_flagged": th["fold"].get("fold_flagged"),
                        "nms": a.nms,
                        "objectness": a.objectness,
                        "obj_keep": a.obj_keep if obj_test is not None else None,
                        "obj_threshold": thr,
                        "obj_alpha": alpha if obj_test is not None else None,
                        "proposals": int(keep.sum()),
                        "detections": sum(len(d[2]) for d in dets.values()),
                        "unknown_detections": sum(int((d[2] == C.UNKNOWN).sum()) for d in dets.values()),
                        "proposals_kept": float(keep.mean()),
                        "eval_images": n_eval_images,
                        "list_images": n_list_images,
                        "dedupe": a.dedupe,
                        **{k: v for k, v in res.items() if k not in ("task", "n_known", "per_class_ap50")},
                        **cal,
                        "cal_gt_acc_seen": closed_set_acc(Sv, yv, np.ones(len(yv), bool)),
                        "gt_acc_seen": closed_set_acc(Sg, gy, gd & (gy < n_seen)),
                        "gt_acc_task1": closed_set_acc(Sg, gy, gd & (gy < 20)),
                    }
                    row["total_bytes"] = row["bytes"] + th["rule_bytes"]
                    if isinstance(m, KF.KeyframeMemory):
                        row.update(m.checkpoint_bytes(th["rule"]))
                        row["total_bytes_with_deltas"] = row["bytes_with_deltas"] + th["rule_bytes"]
                    if n_seen == M.N_CLASSES:
                        for key in ("unknown_ap50", "u_recall", "a_ose", "wi"):
                            row[key] = None
                    if hasattr(m, "eps"):
                        row["slda_eps"] = m.eps
                    if hasattr(m, "wd"):
                        row["linear_lr"], row["linear_wd"] = m.lr, m.wd
                    if getattr(m, "info", None):
                        row["kf_pool_accepted"] = m.info["pool_accepted"]
                        row["kf_splits"], row["kf_first"] = m.info["splits"], m.info["first"]
                    if getattr(m, "bias_info", None):
                        row.update({f"kf_{k}": v for k, v in m.bias_info.items()})
                    rows.append(row)
                    per_class += [
                        {
                            "method": m.name,
                            "task": t + 1,
                            "threshold_rule": th["rule"],
                            "obj_alpha": row["obj_alpha"],
                            "class": c,
                            "ap50": v,
                        }
                        for c, v in res["per_class_ap50"].items()
                    ]
                    runlog.write_metrics(run_dir, rows)
                    runlog.write_metrics(run_dir, per_class, "per_class.csv")
                    extra = f"  alpha {alpha:g}  cal known mAP {cal['cal_known_map50']:.2f}" if cal else ""
                    log.info(
                        f"{m.name} task {t + 1} rule {th['rule']}:{extra}  known mAP {row['known_map50']:.2f}  "
                        f"U-Recall {row['u_recall']}  A-OSE {row['a_ose']}  WI {row['wi']}  bytes {row['total_bytes']}  "
                        f"learn {learn_sec:.1f}s"
                    )
    log.info(f"done in {time.time() - t0:.0f}s; results in {run_dir}")


if __name__ == "__main__":
    main()
