"""Focused CPU test, no dataset / SAM / DINOv2 download: the same raw proposals, features and memory give the same known
and unknown detections through the eval path (open_world.Split + detect) and the demo path (coco_detect.detect_image),
including images with no SAM mask.   .venv/bin/python scripts/test_sam_infer.py   (or pytest)"""
import os, sys, tempfile
import numpy as np, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import coco_detect as cd, open_world as ow, sam_props as sp

D, H, W = 16, 200, 200
rng = np.random.default_rng(0)


def fake_memory():
    """3 keyframes (class 0, class 1, background) with 2 directions each, on CPU."""
    t = lambda a: torch.tensor(np.asarray(a, np.float32))
    U = np.linalg.qr(rng.normal(size=(D, 6)))[0].T.reshape(3, 2, D)
    m = dict(label=np.array([0, 1, cd.BG]), s2=t([1, 1, 1]), logdet=t([0, 0, 0]), prior=t([0, 0, 0]),
             mu=t(rng.normal(size=(3, D)) * 3), U=t(U), lam=t(np.ones((3, 2))))
    m["mu2"] = (m["mu"] ** 2).sum(1)
    m["umu"] = torch.einsum("krd,kd->kr", m["U"], m["mu"])
    m["obj"] = torch.tensor(m["label"] != cd.BG)
    return m


def box_mask(x0, y0, x1, y1):
    mk = np.zeros((H, W), bool); mk[y0:y1, x0:x1] = True
    return mk


def fake_sam_output():
    """Big mask, a part inside it, a separate small one, plus masks the size floor must drop (tiny, empty)."""
    masks = [box_mask(10, 10, 150, 150), box_mask(30, 30, 100, 100), box_mask(160, 160, 195, 195), box_mask(5, 5, 12, 12), box_mask(0, 0, 0, 0), box_mask(100, 10, 190, 90)]
    return {"masks": masks, "scores": [0.95, 0.9, 0.8, 0.99, 0.99, 0.85]}


def rows_of(rec):
    return np.array([(rec["id"], *map(float, b), -1, s, j) for j, (b, s) in enumerate(zip(rec["boxes"], rec["score"]))], float).reshape(-1, 8)


def eval_path(recs, Xs, m, cal):
    """What open_world.py does: one Split over all images, bits for all rows at once, detect over the split."""
    rows = np.concatenate([rows_of(r) for r in recs])
    X = np.concatenate(Xs).astype(np.float32)
    s = object.__new__(ow.Split)
    s.build(X, rows, {r["id"]: r for r in recs}, {r["id"]: (H, W) for r in recs})
    lab, bo, saved = s.bits(m)
    return s, ow.detect(s, lab, bo, saved, cal=cal), saved


def test_same_detections_eval_and_demo():
    m = fake_memory()
    recs = [sp.mask_record(1, fake_sam_output()), sp.mask_record(2, {"masks": [], "scores": []}), sp.mask_record(3, fake_sam_output())]
    assert [len(r["boxes"]) for r in recs] == [4, 0, 4], "size floor / empty mask handling in mask_record"
    Xs = [rng.normal(size=(len(r["boxes"]), D)) * 2 for r in recs]
    _, bo, _ = cd.score_proposals(m, cd.normalize(np.concatenate([x for x in Xs if len(x)])))
    n_unk = n_known = 0
    for K in (10, 1):
        cal = cd.make_calibration("fake.bin", 2, float(np.median(bo)), 90, 1.0, "novelty", K)
        s, (lab, score, known, unknown), saved = eval_path(recs, Xs, m, cal)
        for rec, X in zip(recs, Xs):
            r = cd.detect_image(rec, H, W, X.astype(np.float32), m, cal)
            i = rec["id"]
            rows = s.by.get(i, np.zeros(0, int))
            assert len(r["boxes"]) == len(rows)
            np.testing.assert_array_equal(r["lab"], lab[rows])
            np.testing.assert_allclose(r["score"], score[rows])
            np.testing.assert_array_equal(rows[r["known"]], known[i])  # same detections, same order
            np.testing.assert_array_equal(rows[r["unknown"]], unknown[i])
            n_known += len(r["known"]); n_unk += len(r["unknown"])
            if not len(rec["boxes"]):
                assert len(r["known"]) == len(r["unknown"]) == 0
    assert n_known and n_unk, "test data should exercise both known and unknown detections"


def test_empty_image_alone():
    m = fake_memory()
    rec = sp.mask_record(7, {"masks": [], "scores": []})
    cal = cd.make_calibration("fake.bin", 2, 10.0, 90, 1.0, "sam", 10)
    r = cd.detect_image(rec, H, W, np.zeros((0, D), np.float32), m, cal)
    assert len(r["known"]) == len(r["unknown"]) == len(r["lab"]) == 0
    s, (lab, score, known, unknown), _ = eval_path([rec], [np.zeros((0, D))], m, cal)
    assert len(known[7]) == len(unknown[7]) == 0


def test_calibration_artifact_roundtrip():
    cal = cd.make_calibration("memory_t1.bin", 20, 123.5, 90, 1.0, "sam", 10)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json")
        import json
        json.dump(cal, open(p, "w"))
        assert cd.load_calibration(p) == cal
        json.dump({**cal, "normalize": "l2"}, open(p, "w"))
        try:
            cd.load_calibration(p)
        except ValueError:
            return
        raise AssertionError("artifact with other feature preprocessing must be refused")


def test_cpu_embed_and_restrict():
    class Fake(torch.nn.Module):  # stands in for DINOv2: pooled pixels -> D features
        def __init__(self):
            super().__init__(); self.lin = torch.nn.Linear(3, D)
        def forward(self, pixel_values):
            return type("O", (), {"pooler_output": self.lin(pixel_values.mean((2, 3)))})()
    model = Fake()
    img = Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    F = cd.embed_crops(model, img, [[10, 10, 50, 50], [60, 60, 40, 40]])
    assert F.shape == (2, D) and F.dtype == torch.float32 and F.device.type == "cpu"
    assert cd.embed_crops(model, img, []).shape[0] == 0
    m = cd.restrict_memory(fake_memory(), [0])
    assert sorted(m["label"].tolist()) == [0, cd.BG] and m["mu"].shape[0] == 2


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
