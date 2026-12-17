"""Toy-set tests for the OWOD evaluation wrapper.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-24
CS 7170 Advanced Perception

Run: python3 -m unittest discover -s tests -v
Checks the wrapper against cases with a known answer, against the official evaluator's own log output, and against a
separate, simple VOC AP computation.
"""

import logging
import os
import re
import sys
import tempfile
import unittest


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pipeline"))
import common as C
import owod_eval as E

XML = "<annotation><size><width>200</width><height>200</height></size>{}</annotation>"
OBJ = "<object><name>{}</name><difficult>{}</difficult><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"


def toy_set(d, images):
    """images: {id: [(name, difficult, xmin, ymin, xmax, ymax)]}; writes XML files and an image list."""
    os.makedirs(os.path.join(d, "Annotations"), exist_ok=True)
    for iid, objs in images.items():
        with open(os.path.join(d, "Annotations", iid + ".xml"), "w") as f:
            f.write(XML.format("".join(OBJ.format(*o) for o in objs)))
    lst = os.path.join(d, "list.txt")
    with open(lst, "w") as f:
        f.write("\n".join(images) + "\n")
    return os.path.join(d, "Annotations"), lst


def box(x1, y1, x2, y2):
    """VOC 1-based inclusive box (as in the XML) -> 0-based continuous detection box."""
    return [x1 - 1, y1 - 1, x2, y2]


class ToyEval(unittest.TestCase):
    def setUp(self):
        """Create an isolated temporary directory for the test fixtures."""
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        # Task 1 knows the 20 VOC classes. "cup" (class 79, task 4) is unknown at task 1.
        self.imgs = {
            "a": [("person", 0, 11, 11, 60, 90), ("cup", 0, 101, 101, 150, 150)],
            "b": [("cat", 0, 20, 20, 80, 80)],
            "c": [("cup", 0, 30, 30, 90, 90), ("dog", 0, 100, 100, 180, 180)],
        }
        self.ann, self.lst = toy_set(self.d, self.imgs)

    def tearDown(self):
        """Release the temporary fixtures after each test."""
        self.tmp.cleanup()

    def dets(self, rows):
        """Group box, score and class arrays by image for the evaluator."""
        out = {}
        for iid, b, s, c in rows:
            bs, ss, cs = out.setdefault(iid, ([], [], []))
            bs.append(b), ss.append(s), cs.append(c)
        return out

    def test_perfect_known_and_unknown(self):
        """Check exact detections of both known and unknown instances."""
        rows = [
            ("a", box(11, 11, 60, 90), 0.9, C.CLASS_INDEX["person"]),
            ("b", box(20, 20, 80, 80), 0.9, C.CLASS_INDEX["cat"]),
            ("c", box(100, 100, 180, 180), 0.9, C.CLASS_INDEX["dog"]),
            ("a", box(101, 101, 150, 150), 0.8, C.UNKNOWN),
            ("c", box(30, 30, 90, 90), 0.8, C.UNKNOWN),
        ]
        r = E.evaluate_owod(self.dets(rows), 0, self.ann, self.lst)
        self.assertAlmostEqual(r["known_map50"] * 20, 300.0)  # 3 of 20 classes have objects, each AP 100
        self.assertAlmostEqual(r["u_recall"], 100.0)
        self.assertEqual(r["a_ose"], 0)

    def test_unknown_called_known_counts_as_ose(self):
        # the unknown cup in image c is labelled "dog" with a box that overlaps it: one unknown detected as known
        """Count an unknown object labeled as known as an open-set error."""
        rows = [("c", box(30, 30, 90, 90), 0.9, C.CLASS_INDEX["dog"])]
        r = E.evaluate_owod(self.dets(rows), 0, self.ann, self.lst)
        self.assertEqual(r["a_ose"], 1)
        self.assertAlmostEqual(r["u_recall"], 0.0)

    def test_no_detections(self):
        """Exercise the evaluator with empty predictions."""
        r = E.evaluate_owod({}, 0, self.ann, self.lst)
        self.assertEqual(r["known_map50"], 0.0)
        self.assertEqual(r["u_recall"], 0.0)

    def test_matches_official_log(self):
        """Compare wrapper results with values logged by the reference evaluator."""
        rows = [
            ("a", box(11, 11, 60, 90), 0.9, C.CLASS_INDEX["person"]),
            ("b", box(20, 20, 80, 80), 0.7, C.CLASS_INDEX["dog"]),
            ("c", box(30, 30, 90, 90), 0.8, C.UNKNOWN),
        ]
        log = logging.getLogger("toy_log")
        lines = []

        class H(logging.Handler):
            def emit(self, rec):
                """Capture the original evaluator log for comparison with wrapper metrics."""
                lines.append(rec.getMessage())

        log.addHandler(H())
        log.setLevel(logging.INFO)
        r = E.evaluate_owod(self.dets(rows), 0, self.ann, self.lst, log=log)
        get = lambda key: float(re.search(rf"^{key}: ([-0-9.e]+)", "\n".join(lines), re.M).group(1))
        self.assertAlmostEqual(r["known_map50"], get("Known AP50"), places=6)
        self.assertAlmostEqual(r["u_recall"], get("Unknown Recall50"), places=6)
        self.assertAlmostEqual(r["unknown_ap50"], get("Unknown AP50"), places=6)
        ose = float(
            re.search(
                r"Absolute OSE \(total_num_unk_det_as_known\): \{50: (?:np\.\w+\()?([0-9.]+)",
                "\n".join(lines),
            ).group(1)
        )
        self.assertEqual(r["a_ose"], int(ose))

    def test_ap_matches_independent_voc_ap(self):
        # 5 detections of "person" on image a (one true box); AP from the area under the monotone PR envelope.
        """Compare AP to an independently calculated VOC precision envelope."""
        gt = (11, 11, 60, 90)
        good, bad = box(*gt), [0, 150, 30, 190]
        order = [(0.9, bad), (0.8, good), (0.7, bad), (0.6, bad)]
        rows = [("a", b, s, C.CLASS_INDEX["person"]) for s, b in order]
        r = E.evaluate_owod(self.dets(rows), 0, self.ann, self.lst)
        # tp at rank 2 only: recall 1 from rank 2 on, precision there 1/2; envelope AP = 0.5
        self.assertAlmostEqual(r["per_class_ap50"]["person"], 50.0, places=4)

    def test_dedupe_changes_only_positives_count(self):
        """Check how duplicate list entries affect the positive count."""
        dup = os.path.join(self.d, "dup.txt")
        with open(dup, "w") as f:
            f.write("a\na\nb\nc\n")
        rows = [("a", box(11, 11, 60, 90), 0.9, C.CLASS_INDEX["person"])]
        as_published = E.evaluate_owod(self.dets(rows), 0, self.ann, dup)["per_class_ap50"]["person"]
        deduped = E.evaluate_owod(self.dets(rows), 0, self.ann, dup, dedupe=True)["per_class_ap50"]["person"]
        self.assertAlmostEqual(deduped, 100.0)
        self.assertAlmostEqual(as_published, 50.0)  # the duplicated image doubles the positives


if __name__ == "__main__":
    unittest.main()
