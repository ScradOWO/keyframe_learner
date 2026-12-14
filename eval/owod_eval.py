"""OWOD metrics through the official ORE evaluator.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

The numbers come from ORE's own code, vendored unchanged in `eval/ore_ref/pascal_voc_evaluation.py` (commit in
`eval/splits/ore_m_owodb/SOURCE_COMMIT.txt`). That file imports detectron2, fvcore, matplotlib and torch only for plumbing
(dataset registry, multi-GPU gather, file opening, Weibull energy fit). This wrapper supplies small stand-ins for those,
loads the vendored file, and calls its `voc_eval` per class and its `compute_WI_at_many_recall_level` method. No metric
is reimplemented here: the aggregation below only averages the per-class values `voc_eval` returns, the way
`PascalVOCDetectionEvaluator.evaluate` does, and `tests/test_owod_eval.py` checks that against the evaluator's own log.

Detections for one image are boxes (x1 y1 x2 y2, 0-based continuous pixels), scores, and labels in ORE class order
(0..79 known-class indices, 80 = unknown). The evaluator adds 1 to xmin and ymin when it writes detections, as ORE does.
"""
import importlib.util
import logging
import os
import sys
import types
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
import common as C

NUM_CLASSES = len(C.CLASSES) + 1  # 80 classes + unknown
WI_RECALL = 0.8                   # the recall level at which ORE-style tables report Wilderness Impact


def _install_stubs():
    """Insert minimal stand-ins for the packages the vendored file imports for plumbing only."""
    if not hasattr(np, "bool"):  # removed in numpy 1.24; the vendored file still writes np.bool
        np.bool = bool
    if not hasattr(np, "str"):
        np.str = str

    def mod(name, **attrs):
        """Register a minimal module for imports made by the upstream evaluator."""
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class PathManager:
        @staticmethod
        def open(path, mode="r"):
            """Use ordinary files in place of the distributed file manager."""
            return open(path, mode)

    class DatasetEvaluator:
        pass

    # Reproduce single-process file access and gathering without Detectron2.
    comm = types.SimpleNamespace(gather=lambda data, dst=0: [data], is_main_process=lambda: True)
    if "fvcore" not in sys.modules:
        mod("fvcore"), mod("fvcore.common")
        mod("fvcore.common.file_io", PathManager=PathManager)
    if "detectron2" not in sys.modules:
        mod("detectron2")
        mod("detectron2.data", MetadataCatalog=None)
        mod("detectron2.utils", comm=comm)
        sys.modules["detectron2.utils.comm"] = comm
    if "matplotlib" not in sys.modules:
        mod("matplotlib"), mod("matplotlib.pyplot")
    try:
        import torch  # noqa: F401  (real torch is fine when present)
    except ImportError:
        mod("torch")
        mod("torch.distributions"), mod("torch.distributions.weibull", Weibull=None)
        mod("torch.distributions.transforms", AffineTransform=None)
        mod("torch.distributions.transformed_distribution", TransformedDistribution=None)
    pkg = types.ModuleType("ore_ref_pkg")
    pkg.__path__ = [os.path.join(HERE, "ore_ref")]
    sys.modules["ore_ref_pkg"] = pkg
    mod("ore_ref_pkg.evaluator", DatasetEvaluator=DatasetEvaluator)


_ORE = None


def ore_module():
    """The vendored ORE evaluation module, loaded once."""
    global _ORE
    if _ORE is None:
        _install_stubs()
        spec = importlib.util.spec_from_file_location("ore_ref_pkg.pascal_voc_evaluation", os.path.join(HERE, "ore_ref", "pascal_voc_evaluation.py"))
        _ORE = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _ORE
        spec.loader.exec_module(_ORE)
    return _ORE


def evaluate_owod(dets, task, ann_dir, imageset_file, dedupe=False, log=None):
    """Known mAP, U-Recall, A-OSE and WI after learning tasks 0..`task` (0-based).

    dets: {image_id: (boxes [N,4], scores [N], labels [N])}. Images missing from `dets` have no detections.
    ann_dir: folder of VOC-style XML (`<id>.xml`). imageset_file: text file with one image id per line.
    dedupe: drop duplicate ids in the image list. The published `all_task_test.txt` has duplicate lines and ORE's code
        counts them twice in the positives; the default (False) reproduces that, True counts each image once.
    log: optional logging.Logger that receives the official evaluator's own log lines.
    """
    mod = ore_module()
    n_prev, n_cur = 20 * task, 20
    n_seen = n_prev + n_cur
    path = imageset_file
    if dedupe:
        with open(imageset_file) as f:
            ids = list(dict.fromkeys(l.strip() for l in f if l.strip()))
        path = os.path.join(os.path.dirname(imageset_file), "_dedup_" + os.path.basename(imageset_file))
        with open(path, "w") as f:
            f.write("\n".join(ids) + "\n")

    # Initialize the upstream evaluator with the current task boundaries.
    ev = object.__new__(mod.PascalVOCDetectionEvaluator)
    ev._dataset_name = "owod"
    ev._anno_file_template = os.path.join(ann_dir, "{}.xml")
    ev._image_set_path = path
    ev._class_names = C.CLASSES + ["unknown"]
    ev._is_2007 = False
    ev._logger = log or logging.getLogger("owod_eval")
    ev.prev_intro_cls, ev.curr_intro_cls = n_prev, n_cur
    ev.total_num_class = NUM_CLASSES
    ev.unknown_class_index = NUM_CLASSES - 1
    ev.num_seen_classes = n_seen
    ev.known_classes = ev._class_names[:n_seen]
    ev.energy_distribution_loaded = False
    ev.reset()
    for iid, (boxes, scores, labels) in dets.items():
        for (x1, y1, x2, y2), s, c in zip(np.asarray(boxes, float).reshape(-1, 4), scores, labels):
            ev._predictions[int(c)].append(f"{iid} {s:.3f} {x1 + 1:.1f} {y1 + 1:.1f} {x2:.1f} {y2:.1f}")

    # Record what the official per-class routine and WI method return while the official evaluate() runs.
    per_class, wi_box = {}, {}
    real_voc_eval = mod.voc_eval

    def recording_voc_eval(detpath, annopath, imagesetfile, classname, **kw):
        """Keep the official per-class output while allowing the original evaluation to continue."""
        out = real_voc_eval(detpath, annopath, imagesetfile, classname, **kw)
        per_class[classname] = out
        return out

    cls = type("RecordingEvaluator", (mod.PascalVOCDetectionEvaluator,), {
        "compute_WI_at_many_recall_level": lambda self, *a: wi_box.setdefault("wi", mod.PascalVOCDetectionEvaluator.compute_WI_at_many_recall_level(self, *a))})
    ev.__class__ = cls
    mod.voc_eval = recording_voc_eval
    try:
        ret = ev.evaluate()
    finally:
        mod.voc_eval = real_voc_eval

    # Report previous, current and all known classes separately.
    names = ev._class_names
    ap = np.array([per_class[n][2] * 100 for n in names])
    rec_last = np.array([per_class[n][0][-1] * 100 if len(per_class[n][0]) else 0.0 for n in names])
    res = {
        "task": task + 1, "n_known": n_seen,
        "known_map50": float(np.mean(ap[:n_seen])),
        "prev_map50": float(np.mean(ap[:n_prev])) if n_prev else None,
        "curr_map50": float(np.mean(ap[n_prev:n_seen])),
        "unknown_ap50": float(ap[-1]),
        "u_recall": float(rec_last[-1]),
        "a_ose": int(np.sum([per_class[n][3] for n in names])),
        "wi": float(wi_box["wi"][WI_RECALL][50]),
        "official_ap50": float(ret["bbox"]["AP50"]),
        "per_class_ap50": {n: float(a) for n, a in zip(names, ap)},
    }
    return res
