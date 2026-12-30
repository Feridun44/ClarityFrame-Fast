import unittest
import cv2 as cv
import numpy as np
import torch

from hizli import v3, v31


class RegionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        f = np.hypot(np.fft.fftfreq(480)[:, None], np.fft.rfftfreq(480))
        big = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(480, 480)))/np.maximum(f, .004)**1.1)
        big = np.clip(128+38*big/big.std(), 0, 255).astype('f')
        def low(y):
            return np.rint(cv.resize(y, (160, 160), interpolation=cv.INTER_AREA))
        # Natural spectrum at full size, a 15 px exposure, then the small frame.
        self.sharp, self.soft, self.turned = low(big), low(cv.blur(big, (15, 1))), low(cv.blur(big, (1, 15)))

    def test_blurred_half_only(self):
        mixed = self.sharp.copy()
        mixed[:, :80] = self.soft[:, :80]
        m = v3.sharp_map([mixed]*3)
        self.assertLess(m[20:-20, 10:50].mean(), .1)
        self.assertGreater(m[20:-20, 110:-10].mean(), .9)
        self.assertLess(np.abs(np.diff(m, axis=1)).max(), .2)

    def test_whole_frame_and_flat(self):
        self.assertGreater(v3.sharp_map([self.sharp]).mean(), .95)
        self.assertLess(v3.sharp_map([self.soft]).mean(), .05)
        self.assertLess(v3.sharp_map([self.turned]).mean(), .05)
        self.assertTrue(np.isfinite(v3.sharp_map([np.full((40, 40), 80, 'f')])).all())

    def test_exposure_is_directional(self):
        focus = np.rint(cv.GaussianBlur(self.sharp, (0, 0), 1.1))
        self.assertGreater(v3.exposure_map([self.soft]).mean(), .8)
        self.assertGreater(v3.exposure_map([self.turned]).mean(), .8)
        self.assertLess(v3.exposure_map([focus]).mean(), .1)
        self.assertLess(v3.exposure_map([self.sharp]).mean(), .05)

    def test_default_is_v3(self):
        # Every V3.1 option is off unless asked for.
        low = [np.repeat(a[..., None], 3, 2).astype('uint8') for a in (self.sharp, np.roll(self.sharp, 1, 1))]
        big = [cv.resize(a, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC) for a in low]
        a = list(v3.refine(low, big, device='cpu'))
        b = list(v3.refine(low, big, device='cpu', gate='global', calibrated=False))
        np.testing.assert_array_equal(a, b)
        quick = list(v3.refine(low, big, device='cpu', solver=v3.QUICK))
        self.assertLess(np.abs(np.float32(a)-quick).mean(), .5)
        with self.assertRaises(ValueError):
            list(v3.refine(low, big, device='cpu', gate='x'))


class Shift(torch.nn.Module):
    """Stands in for the network: adds 10 gray levels and remembers the clip lengths."""
    def __init__(self):
        super().__init__()
        self.p, self.seen = torch.nn.Parameter(torch.zeros(1)), []

    def forward(self, x):
        self.seen.append(x.shape[1])
        return x+10/510


class DeblurTests(unittest.TestCase):
    setUp = RegionTests.setUp

    def bgr(self, y, n):
        return [np.repeat(y[..., None], 3, 2).astype('uint8')]*n

    def test_order_and_count(self):
        for n in (1, 2, 11, 12, 15, 16, 40):
            net = Shift()
            frames = [np.clip(a.astype(int)+i % 3, 0, 255).astype('uint8') for i, a in enumerate(self.bgr(self.soft, n))]
            out = list(v31.deblur(iter(frames), net))
            self.assertEqual(len(out), n)
            for a, b in zip(frames, out):
                ok = a < 240
                self.assertLessEqual(np.abs(b.astype(int)-a-10)[ok].max(), 1)

    def test_sharp_input_is_untouched_and_cut_resets(self):
        net = Shift()
        frames = self.bgr(self.sharp, 20)
        for a, b in zip(frames, v31.deblur(iter(frames), net), strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(net.seen, [])
        frames = self.bgr(self.soft, 5)+self.bgr(255-self.soft, 4)
        self.assertEqual(len(list(v31.deblur(iter(frames), net))), 9)
        self.assertEqual(net.seen, [5, 4])

    def test_steady(self):
        rng = np.random.default_rng(0)
        clean = np.repeat(self.sharp[..., None], 3, 2)
        noisy = [np.clip(clean+rng.normal(0, 4, self.sharp.shape)[..., None], 0, 255).astype('uint8') for _ in range(5)]
        out = list(v31.steady(iter(noisy)))
        self.assertEqual(len(out), 5)
        self.assertLess(np.abs(out[2]-clean).mean(), .8*np.abs(noisy[2]-clean).mean())
        # Nothing crosses a cut, and a single frame passes.
        cut = [noisy[0], 255-noisy[1]]
        for a, b in zip(cut, v31.steady(iter(cut)), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(next(v31.steady(iter(noisy[:1]))), noisy[0])

    def test_map_accepts_every_frame_size(self):
        for h, w in ((48, 64), (48, 66), (47, 65), (192, 426)):
            frames = [np.random.default_rng(i).random((h, w), 'f')*255 for i in range(2)]
            self.assertEqual(v3.exposure_map(frames).shape, (h, w))

    def test_crisp_keeps_mean_and_raises_contrast(self):
        a = self.bgr(self.sharp, 1)
        b = next(v31.crisp(iter(a), .15))
        self.assertAlmostEqual(float(b.mean()), float(a[0].mean()), delta=.5)
        self.assertGreater(b.std(), a[0].std())


if __name__ == '__main__':
    unittest.main()
