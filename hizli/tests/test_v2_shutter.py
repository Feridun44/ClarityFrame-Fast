import unittest
import numpy as np
import cv2 as cv
from hizli.v2_exposure import shutter, features, TRAIN, TEST, restore, spectrum, profile


class ShutterTests(unittest.TestCase):
    def test_kernel(self):
        for v in ((0,0),(3.1,1.9),(-2,6)):
            k = shutter(*v)
            self.assertAlmostEqual(float(k.sum()),1,places=5)
            self.assertTrue(np.allclose(k,k[::-1,::-1],atol=1e-6))
            self.assertGreaterEqual(k.min(),0)

    def test_dc(self):
        x = np.full((128,128,3),120,'uint8')
        b = cv.resize(x,(384,384))
        self.assertLess(np.abs(features(x,b,(4,2))).max(),.001)

    def test_identity(self):
        low = np.zeros((2,128,128,3),'uint8')
        b = np.full((2,384,384,3),52,'uint8')
        ref = spectrum(low)
        model = ref,np.zeros((1,2)),np.zeros_like(profile(ref))[None]
        out,_ = restore(low,b,model,np.zeros(8))
        self.assertTrue(np.array_equal(out,b))
        self.assertFalse(set(TRAIN)&set(TEST))

    def test_boundary(self):
        from hizli.v2_exposure import stabilize
        a = np.full((64,64,3),30,'uint8')
        frames = np.stack([a,a,a+140,a+140])
        self.assertTrue(np.array_equal(stabilize(frames),frames))
