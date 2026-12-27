import unittest
import numpy as np
from hizli.detay import detay


class DetailTest(unittest.TestCase):
    def test_flat(self):
        src = np.full((16, 16, 3), 120, np.uint8)
        out = np.full((48, 48, 3), 128, np.uint8)
        np.testing.assert_array_equal(detay(src, out), out)

    def test_texture_bounded_and_non_mutating(self):
        src = np.full((16, 16, 3), 120, np.uint8)
        src[:, ::2] += 20
        out = np.full((48, 48, 3), 128, np.uint8)
        result = detay(src, out)
        self.assertTrue((out == 128).all())
        self.assertGreater(result.std(), 0)
        self.assertLessEqual(np.abs(result.astype(int) - 128).max(), 14)
        self.assertEqual(result.dtype, np.uint8)
