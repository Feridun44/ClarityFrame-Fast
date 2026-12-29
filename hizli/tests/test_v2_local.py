import unittest
import numpy as np
import cv2 as cv
from hizli.v2_object import motion, real_features, choose, classify, network, VECTORS
from hizli.v2_real import TEST, TRAIN


class LocalMotion(unittest.TestCase):
    def test_no_overlap(self):
        self.assertFalse(set(TRAIN)&set(TEST))

    def test_scene(self):
        a = np.zeros((128,128,3),'uint8')
        f,w,d = motion(a,a+190)
        self.assertFalse(np.any(w))
        self.assertFalse(np.any(f))

    def test_static(self):
        a = np.full((128,128,3),90,'uint8')
        x,obj = real_features([a,a],[cv.resize(a,(384,384))],0)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(obj.any())

    def test_local_decision(self):
        logits = np.zeros((7,7,len(VECTORS)),'f')
        logits[:,:3,1] = 10
        logits[:,4:,10] = 10
        ids = choose(logits)
        self.assertTrue((ids[:,:3]==1).all())
        self.assertTrue((ids[:,4:]==10).all())
        self.assertFalse(ids[:,3].any())

    def test_grid(self):
        a = np.zeros((128,128,3),'uint8')
        self.assertEqual(classify([a,a],network()).shape,(2,7,7,73))
