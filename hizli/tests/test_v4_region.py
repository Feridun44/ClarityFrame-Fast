import unittest
import cv2
import numpy as np
from hizli.v4_carry import Motion, carry, low, sample
from hizli.v4_region import agreement
from hizli.tests.test_v4_carry import scene


def stripes(angle, shift=0., period=16, size=(192, 192), power=50):
    y, x = np.indices(size, np.float32)
    a = np.deg2rad(angle)
    wave = 128 + power * np.sin(2 * np.pi * ((x - shift) * np.cos(a) + y * np.sin(a)) / period)
    return np.repeat(wave[..., None], 3, 2).clip(0, 255).astype(np.uint8)


def inner(a):
    return float(a[32:-32, 32:-32].mean())


class RegionTests(unittest.TestCase):
    def test_same_structure_is_trusted_even_when_softer(self):
        key = scene(0, 1)
        self.assertGreater(inner(agreement(key, key)), .95)
        self.assertGreater(inner(agreement(stripes(30), cv2.GaussianBlur(stripes(30), (0, 0), 2))), .8)

    def test_subpixel_slanted_line_is_trusted(self):
        for shift in (.25, .5):
            self.assertGreater(inner(agreement(stripes(30, shift), stripes(30))), .9)

    def test_crossed_ribs_are_refused(self):
        self.assertLess(inner(agreement(stripes(0), stripes(90))), .1)

    def test_invented_ribs_on_a_smooth_surface_are_refused(self):
        self.assertLess(inner(agreement(stripes(0), np.full((192, 192, 3), 128, np.uint8))), .2)

    def test_repeating_grid(self):
        grid = np.maximum(stripes(0), stripes(90))
        self.assertGreater(inner(agreement(grid, grid)), .9)

    def test_small_brightness_shift_is_ignored_but_a_flash_is_not(self):
        a = stripes(30)
        self.assertGreater(inner(agreement(a, a + 12)), .9)
        self.assertEqual(float(agreement(a, a + 60).max()), 0)

    def test_refusal_is_regional(self):
        guide, key = stripes(0), stripes(0)
        key[:, :96] = stripes(90)[:, :96]
        trust = agreement(key, guide)
        self.assertLess(trust[40:-40, 20:70].mean(), .2)
        self.assertGreater(trust[40:-40, 125:170].mean(), .8)

    def test_odd_and_tiny_sizes(self):
        for size in ((426, 191), (17, 23)):
            image = np.random.default_rng(0).integers(0, 255, (*size, 3), np.uint8)
            self.assertEqual(agreement(image, image).shape, size)

    def test_carry_drops_invented_ribs_and_is_symmetric_in_time(self):
        base = [np.full((192, 192, 3), 128, np.uint8)] * 7
        keys = {0: stripes(0, power=30), 6: base[0]}
        motion, maps = Motion(base), []
        free = carry(base, base, keys, motion)[0]
        held = carry(base, base, keys, motion, check=agreement, maps=maps)[0]
        change = lambda f: np.abs(f[1].astype(int) - 128)[32:-32, 32:-32].mean()
        self.assertLess(change(held), change(free) * .35)
        self.assertEqual((len(maps), maps[0].shape), (7, (192, 192)))
        frames = [scene(i) for i in range(7)]
        keys = {0: scene(0, 1), 6: scene(6, 1)}
        ahead = carry(frames, frames, keys, Motion(frames), check=agreement)[0]
        back = carry(frames[::-1], frames[::-1], {0: keys[6], 6: keys[0]}, Motion(frames[::-1]), check=agreement)[0][::-1]
        self.assertLess(max(np.abs(a.astype(int) - b).mean() for a, b in zip(ahead, back)), 1.)

    def test_hidden_object_and_cut_fall_back(self):
        base = scene(0)
        covered = base.copy()
        covered[60:160, 50:140] = (20, 200, 240)
        maps = []
        carry([base, covered], [base, covered], {0: scene(0, 1)}, Motion([base, covered]), check=agreement, maps=maps)
        self.assertLess(maps[1][85:135, 75:115].mean(), .2)
        other = scene(0)[::-1].copy()
        _, cover = carry([base, other], [base, other], {0: scene(0, 1)}, Motion([base, other]), check=agreement)
        self.assertLess(cover[1], .2)


if __name__ == "__main__":
    unittest.main()
