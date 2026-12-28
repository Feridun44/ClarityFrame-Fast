import unittest
from unittest.mock import patch

import cv2
import numpy as np

import engine
from hizli.akis import KESME
from hizli.hareket import duzelt, hareketli


class HareketTest(unittest.TestCase):
    def setUp(self):
        self.net = np.full((64, 96, 3), 30, np.uint8)
        self.net[:, 38:] = (180, 200, 220)
        self.bulanik = cv2.blur(self.net, (5, 1))
        self.akis = np.zeros((64, 96, 2), np.float32)
        self.akis[..., 0] = -6

    def test_hareket_yonu(self):
        onceki = np.roll(self.bulanik, -6, axis=1)
        yeni = duzelt(self.bulanik, onceki, self.akis)
        self.assertGreater(cv2.PSNR(yeni, self.net), cv2.PSNR(self.bulanik, self.net))
        fark = yeni.astype(int) - self.bulanik
        self.assertLessEqual(np.abs(fark).max(), 6)
        np.testing.assert_array_equal(fark[..., 0], fark[..., 2])
        np.testing.assert_array_equal(yeni[:, :6], self.bulanik[:, :6])
        dik = self.akis[..., ::-1].copy()
        np.testing.assert_array_equal(duzelt(self.bulanik, self.bulanik, dik), self.bulanik)

    def test_net_ve_kesme(self):
        onceki = np.roll(self.net, -6, axis=1)
        np.testing.assert_array_equal(duzelt(self.net, onceki, self.akis), self.net)
        for akis in (self.akis*0, np.full_like(self.akis, KESME)):
            np.testing.assert_array_equal(duzelt(self.bulanik, onceki, akis), self.bulanik)
        self.assertEqual(list(hareketli([])), [])

    def test_hazir_akis(self):
        with patch('hizli.hareket.akis_bul', side_effect=AssertionError):
            gelen = list(hareketli([(self.net, self.akis), (self.bulanik, self.akis)]))
        self.assertEqual(len(gelen), 2)
        self.assertIs(gelen[0][0], self.net)
        self.assertIs(gelen[1][1], self.akis)

    def test_uygulama(self):
        with patch.object(engine, 'FAST_MOTION', True), patch.object(engine, 'fast_size', return_value=True), \
                patch.object(engine, 'probe', return_value={}), patch.object(engine, 'run') as run:
            for preview in (False, True):
                engine.fast_export('a.mp4', 'b.mp4', None, preview=preview)
                self.assertIn('--hareket', run.call_args.args[0])
