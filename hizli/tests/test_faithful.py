import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from hizli import faithful as module


def fake_natural(net, dtype, images):
    fake_natural.scenes.append(0)
    for image in images:
        fake_natural.scenes[-1] += 1
        yield cv.resize(image, None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)


class FaithfulTests(unittest.TestCase):
    def setUp(self):
        fake_natural.scenes = []
        noise = np.random.default_rng(0).random((66, 90, 3), 'f')
        base = cv.normalize(cv.GaussianBlur(noise, (0, 0), 1.5), None, 40, 200, cv.NORM_MINMAX)
        self.dark = [np.roll(base, i, 1).astype('uint8') for i in range(6)]
        self.light = [255-a for a in self.dark]

    def run_mode(self, images, **options):
        with patch.object(module, 'yukle', return_value=(None, None)), \
             patch.object(module, 'natural', fake_natural):
            return list(module.faithful(iter(images), **options))

    def test_keeps_count_size_and_type(self):
        for fast in (True, False):
            out = self.run_mode(self.dark, fast=fast)
            self.assertEqual(len(out), 6)
            self.assertEqual((out[0].shape, out[0].dtype), ((264, 360, 3), np.uint8))

    def test_model_restarts_at_a_cut_and_scenes_do_not_mix(self):
        both = self.run_mode(self.dark+self.light)
        self.assertEqual(fake_natural.scenes, [6, 6])
        alone = self.run_mode(self.light)
        self.assertLess(np.abs(np.float32(both[6])-alone[0]).mean(), .5)

    def test_contrast_can_be_turned_off(self):
        soft = self.run_mode(self.dark, fast=True, contrast=0)
        crisp = self.run_mode(self.dark, fast=True)
        self.assertGreater(crisp[2].std(), soft[2].std())

    def test_empty_input(self):
        self.assertEqual(self.run_mode([]), [])


if __name__ == '__main__':
    unittest.main()
