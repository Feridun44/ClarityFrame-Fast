"""Küçük kayıpsız videolarla doğal piksel ve ayrım denetimi."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hizli.klip_4k import DETAY_ESIK, ORAN_ESIK, gercek_4k, hazirla


class Klip4K(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ham = Path(tmp.name)
        self.cikti = self.ham / "klip"

    def video(self, ad="orman", yumusak=False):
        gri = np.random.default_rng(5).integers(20, 210, (432, 480), dtype=np.uint8)
        if yumusak:
            gri = cv2.GaussianBlur(gri, (0, 0), 2)
        kareler = gri + np.arange(32, dtype=np.uint8)[:, None, None]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                        "-s", "480x432", "-i", "-", "-c:v", "png", str(self.ham / f"{ad}.mov")],
                       input=kareler.tobytes(), check=True)
        return kareler

    def uret(self, **ayar):
        hazirla(self.ham, self.cikti, [], adet=1, surec=1, en_az=400, pencere=(421, 399), **ayar)

    def test_dogal_ardisik_ve_tekrar(self):
        kareler = self.video()
        self.uret()
        p = self.cikti / "egitim/orman_000"
        a = json.loads((p / "ayar.json").read_text())
        sol, ust, w, h = a["pencere"]
        self.assertEqual((w, h), (420, 396))
        x, y = sol + 3*a["x"], ust + 3*a["y"]
        hr = np.load(p / "hr.npy")
        np.testing.assert_array_equal(hr[..., 0], kareler[:, y:y+384, x:x+384])
        self.assertEqual((a["oran"], a["detay"]), gercek_4k(hr[16, :, :, 0]))
        self.assertEqual(np.load(p / "lr.npy").shape, (32, 128, 128, 3))
        with patch("hizli.klip_4k._is") as isci:
            self.uret()
            isci.assert_not_called()
        self.cikti = self.ham / "tekrar"
        self.uret()
        self.assertEqual(a, json.loads((self.cikti / "egitim/orman_000/ayar.json").read_text()))

    def test_ayrim_ve_sinir(self):
        self.video()
        (self.ham / "yok_say.webm").touch()
        (self.ham / "dag.mp4").hardlink_to(self.ham / "orman.mov")
        with self.assertRaisesRegex(ValueError, "GB"):
            self.uret(sinir=.01)
        self.assertFalse(self.cikti.exists())
        hazirla(self.ham, self.cikti, ["dag"], adet=1, surec=2, en_az=400, pencere=(421, 399))
        self.assertTrue((self.cikti / "dogrulama/dag_000/hr.npy").exists())
        self.assertTrue((self.cikti / "egitim/orman_000/lr.npy").exists())
        for ad, internet in (("dogrulama/dag_000", True), ("egitim/orman_000", False)):
            ayar = json.loads((self.cikti / ad / "ayar.json").read_text())
            self.assertEqual(ayar["sinif"] == "internet", internet)
        (self.cikti / "dogrulama/dag_000").rename(self.cikti / "dogrulama/dag_007")
        with self.assertRaisesRegex(ValueError, "Ayrım"):
            self.uret()

    def test_kucuk_ve_yumusak(self):
        gri = self.video(yumusak=True)[0]
        self.assertLess(gercek_4k(gri)[1], DETAY_ESIK)
        with redirect_stdout(StringIO()) as gunluk:
            hazirla(self.ham, self.cikti, [], adet=1)
            self.uret()
        self.assertIn("432 px", gunluk.getvalue())
        self.assertIn("ayrıntı", gunluk.getvalue())
        self.assertFalse(self.cikti.exists())

    def test_dogal_buyutulmus_ve_duz(self):
        gri = np.random.default_rng(7).normal(128, 30, (384, 384)).astype(np.float32)
        gri = cv2.GaussianBlur(gri, (0, 0), .8)
        ufak = cv2.resize(gri, (192, 192), interpolation=cv2.INTER_AREA)
        sahte = cv2.resize(ufak, gri.shape, interpolation=cv2.INTER_CUBIC)
        oran, detay = gercek_4k(gri)
        self.assertGreaterEqual(oran, ORAN_ESIK)
        self.assertGreaterEqual(detay, DETAY_ESIK)
        oran, detay = gercek_4k(sahte)
        self.assertLess(oran, ORAN_ESIK)
        self.assertGreaterEqual(detay, DETAY_ESIK)
        self.assertEqual(gercek_4k(np.zeros_like(gri)), (0., 0.))

    def test_ayni_pencerede_dorduncu_aday(self):
        self.video()
        aday = [(.35, 2.), (.5, .49), (.2, 3.), (.36, .5)]
        from hizli.degrade import ffmpeg
        with patch("hizli.klip_4k.gercek_4k", side_effect=aday) as olc, \
                patch("hizli.degrade.ffmpeg", wraps=ffmpeg) as oku:
            self.uret()
        self.assertEqual(olc.call_count, 4)
        self.assertEqual(sum("-ss" in c.args[0] for c in oku.call_args_list), 1)
        self.assertTrue((self.cikti / "egitim/orman_000/hr.npy").exists())

    def test_yarim_klip_kalmaz(self):
        self.video()
        with patch("numpy.save", side_effect=OSError), self.assertRaises(OSError):
            self.uret()
        self.assertEqual(list((self.cikti / "egitim").iterdir()), [])
