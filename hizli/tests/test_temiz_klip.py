import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hizli.temiz_klip import cevir, hazirla


class TemizKlip(unittest.TestCase):
    def test_hiza_tekrar_ve_devam(self):
        with TemporaryDirectory() as tmp:
            kok = Path(tmp)
            y, x = np.indices((384, 384), dtype=np.float32)
            gri = (110 + 45*np.sin(x/9) + 45*np.cos(y/8)).astype(np.uint8)
            hr = np.broadcast_to(gri[None, :, :, None], (32, 384, 384, 3)).copy()
            hr += np.arange(32, dtype=np.uint8)[:, None, None, None]
            yollar = ["egitim/v01_000", "dogrulama/v01_001"]
            for i, yol in enumerate(yollar):
                klip = kok / str(i) / yol
                klip.mkdir(parents=True)
                np.save(klip / "hr.npy", hr)
            hazirla([kok / "0", kok / "1"], kok / "ilk", surec=2)
            for i, yol in enumerate(yollar):
                klip, hedef = kok / str(i) / yol, kok / "ilk" / yol
                tekrar = kok / "tekrar" / yol
                cevir(klip, tekrar)
                a = json.loads((hedef / "ayar.json").read_text())
                self.assertEqual(a, json.loads((tekrar / "ayar.json").read_text()))
                self.assertEqual(a["sinif"], "temiz4k")
                self.assertTrue(0 <= a["sigma"] <= .5)
                self.assertTrue(a["crf"] is None if i else 16 <= a["crf"] <= 23)
                self.assertTrue((hedef / "hr.npy").is_symlink())
                self.assertEqual((hedef / "hr.npy").resolve(), (klip / "hr.npy").resolve())
                lr = np.load(hedef / "lr.npy")
                self.assertEqual(lr.shape, (32, 128, 128, 3))
                np.testing.assert_array_equal(lr, np.load(tekrar / "lr.npy"))
                for t in (0, 31):
                    ref = cv2.resize(hr[t], (128, 128), interpolation=cv2.INTER_AREA)
                    self.assertLess(cv2.absdiff(lr[t], ref).mean(), 3)
                    if i:
                        bulan = cv2.GaussianBlur(hr[t], (0, 0), max(a["sigma"], 1.0))
                        np.testing.assert_array_equal(lr[t], bulan[1::3, 1::3])
                with patch("hizli.temiz_klip._kucult", side_effect=AssertionError):
                    cevir(klip, hedef)
