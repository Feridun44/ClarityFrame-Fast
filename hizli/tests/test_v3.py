import unittest
import cv2 as cv
import numpy as np

from hizli import v3
from hizli.tests.test_v3_align import scene
from hizli.v2 import gray


def color(y):
    return np.repeat(np.clip(np.rint(y), 0, 255).astype('uint8')[..., None], 3, 2)


def up(a, scale=2):
    return cv.resize(a, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)


def run(low, base=None, **kw):
    base = [up(a) for a in low] if base is None else base
    return list(v3.refine(iter(low), iter(base), device='cpu', **kw))


class RefineTests(unittest.TestCase):
    def setUp(self):
        self.y = scene()[0]

    def test_frozen_video_stays_exactly_as_it_is(self):
        out = run([color(self.y)]*12)
        self.assertEqual(len(out), 12)
        for a in out:
            np.testing.assert_array_equal(a, up(color(self.y)))

    def test_noise_does_not_drift(self):
        rng = np.random.default_rng(0)
        low = [color(self.y+rng.normal(0, 2, self.y.shape)) for _ in range(24)]
        clean = gray(up(color(self.y)))
        error = [np.abs(gray(a)-clean).mean() for a in run(low)]
        self.assertLess(error[-1], 1.15*error[3])

    def test_cut_uses_no_frame_across(self):
        a, b = color(self.y*.4), color(255-self.y*.4)
        together = run([a]*5+[b]*5)
        np.testing.assert_array_equal(together[4], run([a]*5)[4])
        np.testing.assert_array_equal(together[5], run([b]*5)[0])

    def test_moving_object_leaves_no_ghost(self):
        rng = np.random.default_rng(4)
        disc = cv.GaussianBlur(rng.uniform(0, 255, (128, 128)).astype('f'), (0, 0), 1.2)
        disc = cv.normalize(disc, None, 120, 250, cv.NORM_MINMAX)
        ground = self.y*.45
        y, x = np.indices(ground.shape)
        frames = []
        for t in range(8):
            hit = (x-30-6*t)**2+(y-64)**2 < 14**2
            frames.append(np.where(hit, np.roll(disc, 6*t, 1), ground).astype('f'))
        # Uncovered by the disc since the last frame.
        behind = ((x-30-36)**2+(y-64)**2 < 14**2) & ((x-30-42)**2+(y-64)**2 > 16**2)
        mask = up(behind.astype('uint8')*255) > 250
        base = [up(color(f)) for f in frames]
        out = run([color(f) for f in frames], base)
        self.assertLess(np.abs(gray(out[7])-gray(base[7]))[mask].mean(), 2)

    def test_blurred_input_is_left_to_the_other_stages(self):
        soft = cv.blur(self.y, (7, 1))
        self.assertEqual(v3.sharp_enough([soft]), 0)
        rng = np.random.default_rng(1)
        self.assertEqual(v3.sharp_enough([rng.uniform(0, 255, (64, 64)).astype('f')]), 1)

    def test_short_clips_and_bad_arguments(self):
        self.assertEqual(run([]), [])
        self.assertEqual(len(run([color(self.y)])), 1)
        with self.assertRaises(ValueError):
            run([color(self.y)], radius=-1)
        with self.assertRaises(ValueError):
            list(v3.refine(iter([color(self.y)]*2), iter([up(color(self.y))]), device='cpu'))


if __name__ == '__main__':
    unittest.main()
