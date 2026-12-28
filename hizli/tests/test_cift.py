import unittest
from unittest.mock import patch

import numpy as np

import engine
from hizli.akis import KESME
from hizli.cift import cift_yon, komsu, guc


class CiftTest(unittest.TestCase):
    def setUp(self):
        self.k = np.random.default_rng(4).integers(30, 105, (48, 64, 3), dtype=np.uint8)

    def test_sinir(self):
        self.assertEqual(list(cift_yon([])), [])
        tek = list(cift_yon([self.k]))
        self.assertEqual(len(tek), 1)
        np.testing.assert_array_equal(tek[0][0], self.k)
        cift = list(cift_yon([self.k, 255-self.k]))
        for (k, a), ref in zip(cift, (self.k, 255-self.k), strict=True):
            np.testing.assert_array_equal(k, ref)
            self.assertTrue((a == KESME).all())

    def test_iki_yon(self):
        it = iter([self.k, self.k+8, self.k])
        a, b, c = [k for k, _ in cift_yon(it)]
        self.assertGreater(a.mean(), self.k.mean())
        self.assertLess(b.mean(), self.k.mean()+8)
        np.testing.assert_array_equal(a, c)

    def test_donus_ve_renk(self):
        z = np.zeros((*self.k.shape[:2], 2), np.float32)
        for delta, ters in [(8, z+2), (40, z)]:
            self.assertFalse(komsu(self.k, self.k+delta, z, ters).any())
        self.assertEqual(guc(np.zeros_like(self.k)), 0.)

    def test_onizleme(self):
        with patch.object(engine, 'FAST_BIDIRECTIONAL', True), \
                patch.object(engine, 'frame_times', return_value=[0, .1, .2]), \
                patch.object(engine, 'has_times', return_value=True), \
                patch.object(engine, 'fast_size', return_value=(1920,1080)), \
                patch.object(engine, 'probe', return_value={}), \
                patch.object(engine.subprocess, 'run') as run, \
                patch.object(engine, 'fast_export') as export, patch.object(engine, 'still'):
            engine.fast_frame('a.mp4', .1)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index('-frames:v')+1], '3')
            self.assertEqual(export.call_args.kwargs['preview_index'], 1)
            engine.fast_frame('a.mp4', .2)
            self.assertIsNone(export.call_args.kwargs['preview_index'])
