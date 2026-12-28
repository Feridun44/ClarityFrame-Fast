import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from hizli.akis import KESME
from hizli.peak import transfer, learned


class PeakTests(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(9).integers(40,200,(64,64,3),dtype=np.uint8)
        self.flow = np.zeros((64,64,2),np.float32)

    def test_stream(self):
        self.assertEqual(list(transfer([],learned())),[])
        frames = [np.full_like(self.a,i) for i in range(30)]
        with patch('hizli.peak.akis_bul',return_value=self.flow):
            output = list(transfer(iter(frames), learned()))
        np.testing.assert_array_equal(output,frames)

    def test_cuts_and_occlusion(self):
        frames = [self.a,255-self.a]
        for vector in (KESME,10):
            with patch('hizli.peak.akis_bul',return_value=self.flow+vector):
                np.testing.assert_array_equal(list(transfer(frames,learned())),frames)

    def test_peak_recovers_blurred_center(self):
        soft = cv.GaussianBlur(self.a,(3,3),.7)
        with patch('hizli.peak.akis_bul',return_value=self.flow):
            out = list(transfer([self.a,soft,soft,soft],learned()))[2]
        self.assertLess(cv.absdiff(out,self.a).mean(),cv.absdiff(soft,self.a).mean())
        self.assertLessEqual(cv.absdiff(out,soft).max(),14)

    def test_local_and_adjacent_cache(self):
        frames = [self.a, cv.GaussianBlur(self.a,(5,5),1), self.a]
        with patch('hizli.peak.akis_bul',return_value=self.flow) as flow:
            recovered = list(transfer(frames, learned(True),radius=1))
        self.assertEqual(flow.call_count,4)
        self.assertLess(cv.absdiff(recovered[1],self.a).mean(),
                        cv.absdiff(frames[1],self.a).mean())

    def test_exposure_gains(self):
        table = np.asarray(learned(motion=True))
        self.assertEqual(table.shape,(64,))
        self.assertTrue(np.isfinite(table).all())
        self.assertFalse(np.array_equal(table,learned(True)))
        recovered = list(transfer([self.a]*3,table))
        np.testing.assert_array_equal(recovered,[self.a]*3)

    def test_invalid_mode(self):
        from hizli.maximum import maximum
        with self.assertRaises(ValueError):
            list(maximum([],peak='invalid'))
