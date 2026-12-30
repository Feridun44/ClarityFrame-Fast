import unittest
from hizli.v5l import *

class Strokes(unittest.TestCase):
    def test_flat(self):
        y=np.full((1920,1080),113,np.uint8)
        self.assertTrue(np.array_equal(correct(prepare(y,b''),[])[0],y))
    def test_contrast(self):
        y=np.full((1920,1080),35,np.uint8)
        y[:,500:514]=206
        y=cv.GaussianBlur(y,(15,15),3)
        z=correct(prepare(y,b''),[])[0]
        self.assertLessEqual(z.max(),y.max())
        self.assertGreaterEqual(z.min(),y.min())
        self.assertGreater(np.diff(z.astype('f')).max(),np.diff(y.astype('f')).max())
    def test_cut(self):
        x=np.full((960,540),70,np.uint8)
        self.assertIsNone(adjustment(x,x+80,x))
    def test_no_motion_evidence(self):
        y=np.full((960,540),103,np.uint8)
        self.assertFalse(np.any(temporal(y,[(None,None,y+80)]*2)))
        self.assertIsNone(long_exposure(y))
    def test_blur_profile(self):
        x=np.full((256,512),30,np.uint8)
        x[:,200:300]=220
        w,confidence=blur_profile(cv.blur(x,(23,1)))
        self.assertLessEqual(abs(w-23),3)
        self.assertGreater(confidence,.36)
