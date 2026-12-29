import unittest
import cv2 as cv
import numpy as np

from hizli import v2, v3_align


def scene(shift=(.4, -.3), own=(1.2, .8), size=128):
    """Smooth texture, a disc in the middle has its own motion. Returns a, b, true flow."""
    noise = np.random.default_rng(2).uniform(0, 255, (size, size)).astype('f')
    x = cv.normalize(cv.GaussianBlur(noise, (0, 0), 1.6), None, 20, 235, cv.NORM_MINMAX)
    at = v2.grid((size, size))
    c = size/2
    back = at-np.array(shift, 'f')
    inside = np.square(back-np.array(own, 'f')-c).sum(-1) < 28**2
    p = back-inside[..., None]*np.array(own, 'f')
    b = cv.remap(x, p.astype('f'), None, cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101)
    r = np.sqrt(np.square(at-c).sum(-1))
    true = np.array(shift, 'f')+(r < 28)[..., None]*np.array(own, 'f')
    return x, np.clip(b, 0, 255), true, r


class AlignTests(unittest.TestCase):
    def test_camera_and_object_have_their_own_motion(self):
        a, b, true, r = scene()
        error = np.linalg.norm(v3_align.align(a, b)[0]-true, axis=2)
        old = np.linalg.norm(v2.align(a, b)[0]-true, axis=2)
        far = (r > 40) & (r < 55)
        self.assertLess(error[far].mean(), .1)
        self.assertLess(error[r < 20].mean(), .1)
        self.assertLess(error[r < 20].mean(), old[r < 20].mean())

    def test_pure_camera_has_no_local_motion(self):
        a, b, _, _ = scene(own=(0, 0))
        self.assertLess(v3_align.flow(a, b)[1].mean(), .01)

    def test_same_rejections_as_v2(self):
        a, b, _, _ = scene()
        self.assertIsNone(v3_align.align(a, a))
        self.assertIsNone(v3_align.align(a*0, a*0+200))
        self.assertIsNone(v3_align.align(a[:8, :8], b[:8, :8]))

    def test_cached_pairs_give_the_same_result(self):
        a, b, _, _ = scene()
        cached = v3_align.Aligner(2)
        for x, y in ((a, b), (b, a), (a, b)):
            for p, q in zip(cached(x, y), v3_align.align(x, y)):
                np.testing.assert_array_equal(p, q)
        for i in range(4):
            cached(a, b+i+1)
        self.assertEqual(len(cached.pairs), 2)

    def test_flat_image_stays_finite(self):
        a = np.full((64, 64), 90, 'f')
        result = v3_align.align(a, a+1)
        self.assertTrue(result is None or all(np.isfinite(x).all() for x in result))


if __name__ == '__main__':
    unittest.main()
