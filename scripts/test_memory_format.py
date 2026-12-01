import struct
import unittest

import numpy as np

from memory_format import pack, read_patches


class PackagingTest(unittest.TestCase):
    def test_mixed_ranks_and_zero_anchor(self):
        data = struct.pack("<4sII", b"KFM1", 2, 3)
        data += struct.pack("<II6f", 80, 0, 1, -2, .25, 0, 0, 0)
        data += struct.pack("<II10f", 7, 1, .5, 2, .125, -1.1, .2, .75, 3, .6, -.8, 0)
        _, original = read_patches(data)
        stripped = read_patches(pack(data, "int8", 0))[1][1]
        self.assertEqual(stripped[-1].shape, (0, 3))
        self.assertAlmostEqual(stripped[1] * 3, .5 * 2 + 3, places=5)
        self.assertAlmostEqual(stripped[2], 3 * np.log(stripped[1]), places=5)
        for precision, tol in (("int8", .005), ("f16", .001)):
            encoded = pack(data, precision)
            dim, decoded = read_patches(encoded)
            self.assertEqual(dim, 3)
            for a, b in zip(original, decoded, strict=True):
                self.assertEqual(a[:4], b[:4])
                for x, y in zip(a[4:], b[4:], strict=True):
                    np.testing.assert_allclose(x, y, atol=tol, rtol=0)
            with self.assertRaises(ValueError):
                read_patches(encoded[:-1])
