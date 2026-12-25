import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hizli.doku_klip import cikar, dokulu_sec, zamanlar
from hizli.tests.test_akisli import doku


class DokuKlipTest(unittest.TestCase):
    def test_prefers_the_textured_region(self):
        kare = cv2.GaussianBlur(np.tile(doku(480), (1, 4, 1)), (0, 0), 3)
        kare[:, 1200:] = np.tile(doku(480), (1, 4, 1))[:, 1200:]
        x = [dokulu_sec(kare, np.random.default_rng(i))[1] for i in range(6)]
        self.assertGreater(np.mean([3 * v + 384 > 1200 for v in x]), 0.8)
        self.assertIsNone(dokulu_sec(np.zeros((480, 480, 3), np.uint8), np.random.default_rng(0)))

    def test_new_times_fall_between_the_old_ones(self):
        eski = [100 * (.05 + .9 * i / 15) for i in range(16)]
        yeni = zamanlar(100, 16)
        self.assertEqual(len(yeni), 15)
        self.assertTrue(all(a < z < b for a, z, b in zip(eski, yeni, eski[1:])))

    def test_pair_is_aligned(self):
        tam = np.stack([cv2.resize(np.roll(doku(400), i, 1), (480, 432)) for i in range(32)])
        with tempfile.TemporaryDirectory() as t:
            hedef = Path(t) / "egitim/v01_100"
            self.assertEqual(cikar("yol", 1.0, hedef, lambda y, z: tam, 3), "v01_100")
            lr, hr = np.load(hedef / "lr.npy"), np.load(hedef / "hr.npy")
            self.assertEqual((lr.shape, hr.shape), ((32, 128, 128, 3), (32, 384, 384, 3)))
            kucuk = np.stack([cv2.resize(k, (128, 128), interpolation=cv2.INTER_AREA) for k in hr])
            self.assertLess(np.abs(lr.astype(int) - kucuk).mean(), 20)
            with self.assertRaises(ValueError):
                cikar("yol", 1.0, hedef, lambda y, z: tam[:9], 3)


if __name__ == "__main__":
    unittest.main()
