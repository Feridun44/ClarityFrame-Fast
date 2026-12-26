import unittest

import cv2
import numpy as np

from hizli.metrics import AGIRLIK, algi, doku, ssim_y
import math

from hizli.temporal_metrics import gecerli_ciftler, titreme


class Olcum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.a = self.rng.integers(50, 206, (96, 128, 3), dtype=np.uint8)
        self.b = cv2.GaussianBlur(self.a, (0, 0), 2)

    def test_detay(self):
        self.assertAlmostEqual(ssim_y(self.a, self.a), 1)
        self.assertLess(ssim_y(self.a, self.b), 1)
        self.assertLess(doku(self.b), doku(self.a))

    @unittest.skipUnless(AGIRLIK.is_file(), "VGG16 yok")
    def test_algi(self):
        self.assertEqual(algi(self.a, self.a), 0)
        self.assertGreater(algi(self.a, self.b), 0)

    def test_hareket(self):
        a = cv2.GaussianBlur(self.a, (3, 3), 0.8)
        self.assertEqual(titreme([a, a, a]), 0)
        self.assertEqual(titreme([a, a, np.zeros_like(a)]), 0)
        # Hiç geçerli çift yoksa sonuç kusursuz değil, geçersizdir.
        self.assertTrue(math.isnan(titreme([a, np.zeros_like(a)])))
        self.assertEqual(gecerli_ciftler([a, a, np.zeros_like(a)]), [True, False])
        self.assertTrue(math.isnan(titreme([a, a], [False])))
        klip = np.stack([np.roll(a, i, axis=1) for i in range(6)])
        kirli = klip.astype(float) + self.rng.normal(0, 8, klip.shape)
        self.assertLess(titreme(klip), titreme(kirli.astype(np.uint8)))
