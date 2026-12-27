import unittest

import numpy as np

from hizli.keskin import keskinlestir


class Keskin(unittest.TestCase):
    def test_sifir_ve_duz(self):
        kare = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        self.assertIs(keskinlestir(kare, 0), kare)
        kare[:] = [80, 120, 160]
        np.testing.assert_array_equal(keskinlestir(kare, 1), kare)

    def test_kenar_ve_renk(self):
        gri = np.array([80, 80, 80, 90, 130, 140, 140, 140], np.uint8)
        kare = np.tile(gri[None, :, None], (32, 1, 3))
        kare[..., 0] += 20
        sonuc = keskinlestir(kare, 1)
        self.assertEqual(sonuc.dtype, np.uint8)
        self.assertGreater(int(sonuc[0, 4, 1]) - int(sonuc[0, 3, 1]), 40)
        self.assertGreaterEqual(sonuc[..., 1].min(), 80)
        self.assertLessEqual(sonuc[..., 1].max(), 140)
        np.testing.assert_array_equal(sonuc[..., 0] - sonuc[..., 1], 20)

    def test_gurultu(self):
        gri = np.random.default_rng(9).normal(128, 4, (320, 320)).astype(np.uint8)
        kare = np.repeat(gri[:, :, None], 3, axis=2)
        self.assertLessEqual(keskinlestir(kare, 1).std(), 1.1 * gri.std())
