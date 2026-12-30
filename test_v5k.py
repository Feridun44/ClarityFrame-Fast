import unittest
from hizli.v5k import *

class AutoTrajectory(unittest.TestCase):
    def test_cut(self):
        x=np.full((960,540),60,np.uint8)
        self.assertIsNone(adjustment(x,x,x+100))

    def test_still(self):
        x=np.full((960,540),100,np.uint8)
        np.testing.assert_array_equal(adjustment(x,x,x),0)

    def test_jitter(self):
        x=cv.GaussianBlur(np.random.default_rng(43).integers(0,255,(960,540),dtype=np.uint8),(5,5),1)
        a=np.roll(x,1,axis=1)
        field=adjustment(a,x,x)
        self.assertLessEqual(np.max(np.linalg.norm(field,axis=2)),.571)
        self.assertLess(cv.absdiff(warp(a,field,1),x).mean(),cv.absdiff(a,x).mean())
