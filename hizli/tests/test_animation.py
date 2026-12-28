import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from hizli.animation import restore


class AnimationTests(unittest.TestCase):
    def test_cut_and_static(self):
        a = np.full((64, 80, 3), 215, np.uint8)
        b = 255-a
        self.assertEqual(list(restore([])), [])
        for seq in ([a], [a, b, a], [a, a, a]):
            np.testing.assert_array_equal(list(restore(seq)), seq)

    def test_horizontal_blur(self):
        image = np.full((64, 96, 3), 48, np.uint8)
        image[:, 42:70] = 180
        image = cv.GaussianBlur(image, (11, 1), 2)
        seq = [np.roll(image, dx, 1) for dx in (-8, 0, 8)]
        def displacement(a, b):
            d = np.zeros((*a.shape[:2], 2), np.float32)
            d[..., 0] = np.argmax(b[0,:,0]) - int(np.argmax(a[0,:,0]))
            return d
        with patch('hizli.animation.akis_bul', displacement):
            out = list(restore(seq))[1]
        self.assertGreater(int(out[32,44,0])-int(out[32,39,0]),
                           int(image[32,44,0])-int(image[32,39,0]))
        self.assertLessEqual(cv.absdiff(image, out).max(), 9)

    def test_reject_inconsistent_flow(self):
        a = np.random.default_rng(0).integers(0, 255, (80, 96, 3), dtype=np.uint8)
        bad = np.full((80, 96, 2), 8, np.float32)
        with patch('hizli.animation.akis_bul', return_value=bad):
            np.testing.assert_array_equal(list(restore([a, a])), [a, a])
