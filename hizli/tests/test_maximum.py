import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from hizli.maximum import candidate_score, choose, enhance, maximum, profile, scenes, strokes


class TestMaximum(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((96,128,3),110,np.uint8)
        cv.putText(self.frame,'A7+', (4,60),cv.FONT_HERSHEY_SIMPLEX,1.5,(235,235,235),3)

    def test_scene_reset(self):
        black = np.zeros_like(self.frame)
        self.assertEqual([k for k,_ in scenes([black,black,255-black,255-black,black])],[0,0,1,1,2])

    def test_strokes(self):
        mask = strokes(self.frame[...,0])
        self.assertGreater(mask.max(),.5)
        self.assertEqual(mask[0,0],0)
        self.assertTrue(np.isfinite(enhance(self.frame,None,profile([self.frame]))).all())

    def test_color(self):
        gray = np.full_like(self.frame,127)
        p = profile([gray])
        self.assertEqual((p['contrast'],p['saturation']),(1,1))
        np.testing.assert_array_equal(gray,enhance(gray,gray,p))
        faded = np.full_like(gray,(95,105,110))
        faded[:,64:] += 55
        p = profile([faded])
        self.assertGreater(p['contrast'],1)
        self.assertGreater(p['saturation'],1)
        self.assertLessEqual(p['saturation'],1.16)

    def test_cuts_and_tail(self):
        seq = [self.frame]*14 + [np.zeros_like(self.frame)]*2
        def fake_gan(batch,model):
            return (cv.resize(a,None,fx=4,fy=4) for a in batch)
        with patch('hizli.maximum.yukle',return_value=(None,None)), \
             patch('hizli.maximum.choose',side_effect=lambda a,*_:dict(profile(a),model='anime')) as select, \
             patch('hizli.maximum.restore',side_effect=lambda a,_:a), \
             patch('hizli.maximum.gan',side_effect=fake_gan):
            out = list(maximum(iter(seq)))
        self.assertEqual(len(out),len(seq))
        self.assertEqual(select.call_count,2)
        self.assertFalse(out[-1].any())

    def test_ranking(self):
        a = self.frame
        good = cv.resize(a,None,fx=4,fy=4,interpolation=cv.INTER_CUBIC)
        bad = np.full_like(good,110)
        self.assertGreater(candidate_score(a,good),candidate_score(a,bad))
        for name in ('natural','anime'):
            with patch('hizli.maximum.natural',return_value=[good if name=='natural' else bad]), \
                 patch('hizli.maximum.gan',return_value=[bad if name=='natural' else good]):
                self.assertEqual(choose([a],None,None)['model'],name)

    def test_detail_history_reduces_flicker_without_crossing_cut(self):
        from hizli.maximum import lock_detail
        frame = np.full((256,256,3),100,np.uint8)
        changed = frame.copy()
        changed[:,120:124] = 112
        cut = np.full_like(frame,250)
        a,b,c = lock_detail([frame,changed,cut])
        np.testing.assert_array_equal(a,frame)
        self.assertLess(float(b[:,120:124].mean()),112)
        np.testing.assert_array_equal(c,cut)
