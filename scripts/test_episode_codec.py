import os
import struct
import tempfile
import unittest
import zlib

import numpy as np

from episode_codec import CEN, HEAD, Archive, _pack, _unpack, encode, load, rel_err, save

D = 8


def kfm1(patches):
    """KFM1 bytes from (label, mu, U) with U orthonormal rows."""
    out = struct.pack("<4sII", b"KFM1", len(patches), D)
    for label, mu, u in patches:
        out += struct.pack("<IIfff", label, len(u), 1, 0, 0) + np.float32(mu).tobytes() + np.ones(len(u), "<f4").tobytes() + np.float32(u).tobytes()
    return out


def rms1(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True))


rng = np.random.default_rng(0)
Q = np.linalg.qr(rng.normal(size=(D, D)))[0].T  # orthonormal rows
MU3, MU7 = np.float32(Q[0] * D**0.5), np.float32(rms1(rng.normal(size=D)))
DICT = kfm1([(3, MU3, Q[1:3]), (7, MU7, Q[:0]), (3, -MU3, Q[1:2])])
# x = cos(t) mu + sin(t) sqrt(D) q1 keeps rms 1 and lies in the span of patch 0, so k = 1 pca is near exact
PCA_ROW = np.float32(np.cos(.5) * Q[0] * D**0.5 + np.sin(.5) * D**0.5 * Q[1])


class EpisodeCodecTest(unittest.TestCase):
    def test_offline_margin_preserves_self_retrieval(self):
        from episode_codec import angular_limits
        from episode_retrieval import nearest
        X = np.float32(rms1(np.random.default_rng(12).normal(size=(64, D))))
        limits = angular_limits(X, batch=7)
        np.testing.assert_allclose(limits, angular_limits(X, batch=len(X)))
        for dictionary in (None, DICT):
            a = Archive(encode(X, np.full(len(X), 3), dictionary, .75, row_ceilings=limits), dictionary)
            _, Y = a.decode_all()
            self.assertTrue((rel_err(X, Y) <= limits).all())
            np.testing.assert_array_equal(nearest(Y, X), np.arange(len(X)))
        with self.assertRaises(ValueError):
            encode(X, np.full(len(X), 3), None, .5, row_ceilings=[-1])

    def test_modes_interleaved_labels_and_random_access(self):
        X = np.stack([PCA_ROW, rms1(rng.normal(size=D)), MU7, MU3, -MU3, rms1(rng.normal(size=D))]).astype(np.float32)
        y = np.array([3, 9, 7, 3, 3, 9])  # label 9 has no patch -> raw escape keeps it
        legacy = encode(X, y, DICT, .05, v1=True)
        self.assertEqual(legacy[:4], b"KFE1")  # KFE1 stays writable and readable
        a = Archive(legacy, DICT)
        self.assertEqual(a.accounting()["mix"], {"anchor": 3, "pca": 1, "raw16": 2, "raw32": 0})
        for i in (5, 0, 3, 1, 4, 2):
            lab, v = a.row(i)
            self.assertEqual(lab, y[i])
            self.assertLessEqual(rel_err(X[i], v), .05)
        self.assertEqual(Archive(encode(X[1:2], y[1:2], DICT, 1e-12, v1=True), DICT).accounting()["mix"]["raw32"], 1)
        for bad, exc in ((-1, IndexError), (6, IndexError), (1.0, TypeError), (True, TypeError)):
            with self.assertRaises(exc):
                a.row(bad)

    def test_true_error_bound_on_decoded_rows(self):
        X = np.float32(rms1(MU3 + rng.normal(scale=.6, size=(200, D))))
        for t in (.25, .5, .75):
            a = Archive(encode(X, np.full(200, 3), DICT, t), DICT)
            lab, Y = a.decode_all()
            self.assertTrue((lab == 3).all())
            self.assertLessEqual(rel_err(X, Y).max(), t)

    def test_rejects_bad_inputs_dictionary_and_corruption(self):
        X, y = np.float32(rms1(rng.normal(size=(4, D)))), np.array([3, 7, 3, 9])
        data = encode(X, y, DICT, .25)
        for args in ((X[:, :4], y), (X * 2, y), (np.where(X > 0, np.nan, X), y), (X, y[:3]), (X, -y), (X, y * 1.0)):
            with self.assertRaises(ValueError):
                encode(*args, DICT, .25)
        with self.assertRaises(ValueError):  # wrong dictionary
            Archive(data, kfm1([(3, MU3, Q[1:3]), (7, -MU7, Q[:0])]))
        with self.assertRaises(ValueError):  # flipped byte without fixing the checksum
            Archive(data[:-5] + bytes([data[-5] ^ 1]) + data[-4:], DICT)
        body = bytearray(data[:-4])
        body[HEAD.size + 4 : HEAD.size + 8] = struct.pack("<I", 1)  # second offset points inside the first packet
        with self.assertRaises(ValueError):  # corrupt offsets even with a valid checksum
            Archive(bytes(body) + struct.pack("<I", zlib.crc32(body)), DICT)

    def test_pack_little_endian_and_dim_not_divisible_by_width(self):
        self.assertEqual(_pack([1, 2, 3, 0], 2), bytes([1 | 2 << 2 | 3 << 4]))
        for b in (1, 2, 4):
            for dim in (1, 3, 5, 7, 9):
                codes = rng.integers(0, 2**b, dim)
                buf = _pack(codes, b)
                self.assertEqual(len(buf), -(-dim * b // 8))
                np.testing.assert_array_equal(_unpack(buf, dim, b), codes)
        with self.assertRaises(ValueError):  # nonzero padding bits are rejected
            _unpack(bytes([0xF0]), 3, 2)
        self.assertTrue((np.diff(CEN[4]) > 0).all() and abs(CEN[1][1] - (2 / np.pi) ** .5) < 1e-5)

    def test_scalar_only_roundtrip_without_dictionary_and_full_accounting(self):
        for dim in (3, 5, 7):
            X = np.float32(rms1(rng.normal(size=(30, dim))))
            y = rng.integers(0, 2**32, 30)
            for t in (.5, .1, .02):
                data = encode(X, y, None, t)
                self.assertEqual(data[:4], b"KFE2")
                a = Archive(data, None)
                lab, Y = a.decode_all()
                np.testing.assert_array_equal(lab, y)
                self.assertLessEqual(rel_err(X, Y).max(), t)
                acc = a.accounting()
                self.assertEqual(acc["header"] + acc["offsets"] + acc["codes"] + acc["scalar"] + acc["literals"], len(data))
                self.assertEqual(acc["codes"], 0)

    def test_ceiling_rounding_never_loosens_tolerance(self):
        X = np.float32(rms1(rng.normal(size=(50, 6))))
        for t in (.1, .3, 1 / 3, .7):
            a = Archive(encode(X, np.zeros(50, int), None, t), None)
            self.assertLessEqual(a.ceiling, t)
            self.assertLessEqual(rel_err(X, a.decode_all()[1]).max(), t)

    def test_hybrid_never_larger_than_scalar_and_wrong_dictionary(self):
        X = np.float32(np.vstack([[MU3] * 5, rms1(MU3 + rng.normal(scale=.6, size=(30, D))), rms1(rng.normal(size=(10, D)))]))
        y = np.array([3] * 35 + [9] * 10)
        sc, hy = encode(X, y, None, .1), encode(X, y, DICT, .1)
        a, b = Archive(sc, None), Archive(hy, DICT)
        self.assertTrue((np.diff(b.off) <= np.diff(a.off)).all())
        self.assertLess(b.off[-1], a.off[-1])  # anchors strictly beat scalar here
        np.testing.assert_array_equal(b.decode_all()[0], y)
        self.assertLessEqual(rel_err(X, b.decode_all()[1]).max(), .1)
        for wrong in (None, kfm1([(3, -MU3, Q[1:3])])):
            with self.assertRaises(ValueError):
                Archive(hy, wrong)

    def test_save_reload_and_refuse_overwrite(self):
        X, y = np.float32(rms1(rng.normal(size=(3, D)))), np.array([3, 9, 7])
        data = encode(X, y, DICT, .5)
        with tempfile.TemporaryDirectory() as d:
            p, m = os.path.join(d, "a.kfe"), os.path.join(d, "m.bin")
            save(m, DICT)
            save(p, data)
            with self.assertRaises(FileExistsError):
                save(p, data)
            np.testing.assert_array_equal(load(p, m).decode_all()[1], Archive(data, DICT).decode_all()[1])


if __name__ == "__main__":
    unittest.main()
