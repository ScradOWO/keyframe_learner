"""Tiny checks for objectness.py: .venv/bin/python scripts/test_objectness.py (or pytest)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import objectness as ob


def test_folds():
    ids = [7, 3, 11, 5, 1, 9, 13, 2, 4, 8, 6]
    f = ob.folds(ids)
    assert f == ob.folds(ids[::-1]) and set(f) == set(ids) and set(f.values()) == set(range(5))  # deterministic, covers
    sizes = np.bincount(list(f.values()))
    assert sizes.max() - sizes.min() <= 1


def test_fit_predict_separable():
    r = np.random.RandomState(0)
    y = np.r_[np.zeros(200), np.ones(200)]
    X = r.randn(400, 3) + 3 * y[:, None] * np.array([1, 0, 0])
    p = ob.fit_predict(X[::2], y[::2], X[1::2])
    assert ((p > 0.5) == (y[1::2] > 0)).mean() > 0.9


def test_geometry_containment():
    # mask 1 (area 100) lies inside credible mask 0 (area 400): C[1, 0] = 1, C[0, 1] = 0.25
    C = np.array([[1, 0.25], [1, 1.0]])
    box = np.array([[0, 0, 25, 25], [0, 0, 12, 12.0]])
    F = ob.geometry(box, np.array([400.0, 100]), np.array([0.9, 0.8]), 10000.0, C, np.array([5.0, 5]), np.array([1.0, 1]))
    assert F[1, 4] == 1 and F[1, 5] == 1 and F[0, 4] == 0 and F[0, 6] > 0 and F[1, 6] == 0  # contained, credible, parent has a child


def test_save_load_parity():
    import tempfile
    r = np.random.RandomState(1)
    F = r.randn(300, len(ob.FEATURES)); y = (F[:, 0] + 0.3 * r.randn(300) > 0).astype(float)
    model = ob.fit(F, y)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.json")
        ob.save(path, model, dict(memory=dict(name="memory.bin", sha256="0" * 64)))
        m2 = ob.load(path)
        assert np.array_equal(ob.predict(model, F), ob.predict(m2, F))  # exact round trip
        try:
            ob.save(path, model, {}); assert False, "overwrote"
        except FileExistsError:
            pass
        from pathlib import Path
        file = Path(path)
        file.write_text(file.read_text().replace('"l2": 1.0', '"l2": 2.0'))
        try:
            ob.load(path); assert False, "tamper undetected"
        except ValueError as e:
            assert "checksum" in str(e)
    # score_image == feature path used by evaluate, on a 2-mask image
    C = np.array([[1, 0.25], [1, 1.0]]); box = np.array([[0, 0, 25, 25], [0, 0, 12, 12.0]])
    area, iou, saved, bo = np.array([400.0, 100]), np.array([0.9, 0.8]), np.array([5.0, -3]), np.array([1.0, 2])
    s = ob.score_image(m2, box, area, iou, 10000.0, C, saved, bo)
    assert np.array_equal(s, ob._candidate(m2, ob.geometry(box, area, iou, 10000.0, C, saved, bo), saved)) and s.shape == (2,)
    assert len(ob.score_image(m2, np.zeros((0, 4)), [], [], 1.0, np.zeros((0, 0)), [], [])) == 0


if __name__ == "__main__":
    for t in (test_folds, test_fit_predict_separable, test_geometry_containment, test_save_load_parity):
        t(); print("ok", t.__name__)
