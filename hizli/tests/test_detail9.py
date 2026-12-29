import unittest
import numpy as np

from hizli.detail9 import render


class Detail9Test(unittest.TestCase):
    def test_scenes_do_not_bleed(self):
        frames = [np.full((64, 36, 3), k, np.uint8) for k in (0, 255, 0)]
        actual = list(render(zip(frames, frames), (54, 96)))
        self.assertEqual(len(actual), 3)
        for img, expected in zip(actual, frames):
            self.assertEqual(img.shape, (96, 54, 3))
            self.assertTrue(np.all(img == expected[0, 0]))

    def test_single_frame(self):
        a = np.full((64, 36, 3), 55, np.uint8)
        np.testing.assert_array_equal(list(render([(a, a)], (36, 64))), [a])
