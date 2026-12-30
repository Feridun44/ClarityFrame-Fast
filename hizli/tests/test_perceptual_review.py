import unittest
import numpy as np
from hizli.detail_consensus import enhance, prepare
from hizli.perceptual_review import scores, common_motion, difference


class TestReview(unittest.TestCase):
    def test_identity_scores(self):
        gray = np.random.default_rng(12).integers(0,255,(128,144),dtype='uint8')
        np.testing.assert_allclose(scores(gray,gray),[1,1,1],atol=1e-5)
        pos,valid=common_motion(gray,gray)
        self.assertGreater(valid.mean(),.9)
        self.assertLess(difference(gray,gray,pos,valid)[0],.001)

    def test_mismatch(self):
        f=np.zeros((100,120,3),'uint8')
        with self.assertRaises(ValueError):
            list(enhance([f],[]))
        with self.assertRaises(ValueError):
            prepare(f,f[:99])

    def test_single_and_cut(self):
        frames=[np.full((143,155,3),i,'uint8') for i in (40,190)]
        generated=[f+8 for f in frames]
        actual=list(enhance(frames,generated))
        self.assertEqual(len(actual),2)
        for i,f in enumerate(actual):
            np.testing.assert_array_equal(f,next(enhance([frames[i]],[generated[i]])))

    def test_time_reversal(self):
        rng=np.random.default_rng(12)
        frames=[rng.integers(110,127,(128,160,3),dtype='uint8') for _ in range(4)]
        out=list(enhance(frames,frames))
        reverse=list(enhance(frames[::-1],frames[::-1]))
        np.testing.assert_allclose(out,reverse[::-1],atol=1)
