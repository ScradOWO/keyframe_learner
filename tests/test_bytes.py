"""Tests for the shared byte counter. Authors: Atharva Keskar, Romit Basak, Darshan Kedari. 2026-11-24. CS 7170 Advanced Perception."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import bytes as B


class Bytes(unittest.TestCase):
    def test_floats_count_f16_whatever_dtype(self):
        """Charge two bytes per float regardless of the working precision."""
        self.assertEqual(B.count_bytes(np.zeros((10, 768), np.float32)), 10 * 768 * 2)
        self.assertEqual(B.count_bytes(np.zeros((10, 768), np.float16)), 10 * 768 * 2)

    def test_ints_keep_their_width(self):
        """Preserve the actual width of integer labels."""
        self.assertEqual(B.count_bytes(np.zeros(10, np.uint8)), 10)
        self.assertEqual(B.count_bytes(B.Ints(10, 4)), 40)

    def test_knn_matches_hand_count(self):
        """Count all stored features and labels for nearest neighbor."""
        self.assertEqual(B.count_bytes(B.knn_parts(1000)), 1000 * 768 * 2 + 1000)

    def test_deltas_are_separable(self):
        """Count coefficients separately from the inference state."""
        with_d = B.count_bytes(B.keyframe_parts(50, 768, 16, n_deltas=1000))
        without = B.count_bytes(B.keyframe_parts(50, 768, 16))
        self.assertEqual(with_d - without, 1000 * 16 * 2)

    def test_unknown_type_fails(self):
        """Reject storage records with unsupported types."""
        with self.assertRaises(TypeError):
            B.count_bytes("x")


if __name__ == "__main__":
    unittest.main()
