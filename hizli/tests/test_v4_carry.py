import unittest
import cv2
import numpy as np
from hizli.v4_carry import Motion, carry, low, time_weight


def scene(shift, detail=0, size=(240, 192)):
    rng = np.random.default_rng(1)
    wide = cv2.GaussianBlur(rng.integers(0, 256, (size[0], size[1] + 80, 3), np.uint8).astype(np.float32), (0, 0), 7)
    wide = np.clip((wide - wide.mean()) * 9 + 128, 30, 225)
    fine = cv2.GaussianBlur(rng.normal(0, 60, wide.shape).astype(np.float32), (0, 0), 1.2)
    return np.clip(wide + detail * fine, 0, 255).astype(np.uint8)[:, 40 + shift:40 + shift + size[1]]


class CarryTests(unittest.TestCase):
    def test_detail_follows_motion(self):
        bases = [scene(2 * i) for i in range(5)]
        out, cover = carry(bases, bases, {0: scene(0, 1)}, Motion(bases))
        fine = lambda f: (f.astype(np.float32) - low(f))[40:-40, 40:-40].ravel()
        self.assertGreater(np.corrcoef(fine(out[4]), fine(scene(8, 1)))[0, 1], .8)
        self.assertGreater(cover[4], .6)

    def test_unrelated_key_falls_back(self):
        bases = [scene(0), scene(0)[::-1].copy()]
        out, cover = carry(bases, bases, {0: scene(0, 1)}, Motion(bases))
        self.assertLess(cover[1], .2)
        self.assertLess(np.abs(out[1].astype(int) - bases[1]).mean(), 3)

    def test_odd_size_and_single_frame(self):
        base = scene(0, size=(426, 191))
        out, _ = carry([base], [base], {0: base}, Motion([base]))
        self.assertEqual(out[0].shape, base.shape)
        self.assertLessEqual(np.abs(out[0].astype(int) - base).max(), 1)

    def test_keys_swap_once_in_the_middle(self):
        w = [time_weight(i, 0, 16) for i in range(17)]
        self.assertEqual((w[0], w[8], w[16]), (1, .5, 0))
        for i in range(17):
            self.assertAlmostEqual(w[i] + time_weight(i, 16, 0), 1, 5)

    def test_keys_outside_the_shot_are_refused(self):
        with self.assertRaises(ValueError):
            carry([scene(0)], [scene(0)], {3: scene(0)}, None)


if __name__ == "__main__":
    unittest.main()
