"""Küçük yayınların model girişine dönüşümü."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from engine import model_filter, model_input
from hizli.degrade import _h264, dusuk, internet
from hizli.internet_clips import _isler, cevir


class Dusuk(unittest.TestCase):
    def test_okuma(self):
        for h in (144, 240, 288, 360, 480, 720, 1080):
            for kaynak in ((h, 2*h), (2*h, h)):
                w, boy = model_input(*kaynak)
                yontem = "bicubic" if h < 360 else "area"
                for renk in ("", "in_color_matrix=bt709:"):
                    self.assertEqual(model_filter(*kaynak, w, boy, renk),
                        f"scale={w}:{boy}:{renk}flags={yontem}+accurate_rnd+full_chroma_int")

    def test_hiza_ve_tekrar(self):
        doku = np.random.default_rng(33).integers(20, 235, (60, 80), dtype=np.uint8)
        gri = cv2.resize(doku, (1440, 1080), interpolation=cv2.INTER_CUBIC)
        tam = np.broadcast_to(gri[None, :, :, None], (2, 1080, 1440, 3)).copy()
        hedef = cv2.resize(gri, (480, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
        for tohum, kisa in ((3, 144), (1, 240), (4, 288)):
            lr, a = dusuk(tam, np.random.default_rng(tohum))
            self.assertEqual(a["kisa"], kisa)
            self.assertTrue(.03 <= a["bpp"] <= .15)
            self.assertEqual(lr.shape, (2, 360, 480, 3))
            self.assertEqual(lr.dtype, np.uint8)
            # Hatanın gradyana izdüşümü, iki eksende piksel cinsinden kayma.
            hata = lr[..., 0].mean(0) - hedef
            for yon in np.gradient(hedef):
                kayma = (hata * yon).mean() / (yon * yon).mean()
                self.assertLess(abs(kayma), .16)
            if kisa == 144:
                tekrar, b = dusuk(tam, np.random.default_rng(tohum))
                self.assertEqual(a, b)
                np.testing.assert_array_equal(lr, tekrar)

    def test_eski_internet(self):
        tam = np.random.default_rng(5).integers(0, 256, (4, 288, 384, 3), dtype=np.uint8)
        lr, a = internet(tam, np.random.default_rng(42))
        self.assertEqual(a, dict(sinif="internet", filtre="area", sigma=.35110275180164185,
                                 crf=26, bpp=.07964603998331024, keskin=0., yaricap=.7565064087325897))
        # Aynı yerel kodlayıcıyla eski işlemler, sürüme bağlı dosya özeti yerine.
        yukle = _h264(tam, "-preset", "veryfast", "-crf", 26)
        ufak = np.stack([cv2.resize(cv2.GaussianBlur(k, (0, 0), a["sigma"]), (128, 96),
                                    interpolation=cv2.INTER_AREA) for k in yukle])
        hiz = round(1.6 * a["bpp"] * 128 * 96 * 25)
        eski = _h264(ufak, "-profile:v", "main", "-b:v", hiz, "-maxrate", 2*hiz, "-bufsize", 4*hiz)
        np.testing.assert_array_equal(lr, eski)

    def test_klasorler_ve_devam(self):
        with TemporaryDirectory() as tmp:
            kok = Path(tmp)
            a, b, hedef = kok / "ilk", kok / "doku", kok / "yeni"
            for p in (a / "egitim/v01_000", a / "dogrulama/v02_000", b / "egitim/v01_100",
                      hedef / "egitim/v01_000"):
                p.mkdir(parents=True)
            isler = list(_isler([a, b], hedef, kok, "dusuk"))
            self.assertEqual([i[1] for i in isler],
                             [hedef / "dogrulama/v02_000", hedef / "egitim/v01_100"])

    def test_klip(self):
        with TemporaryDirectory() as tmp:
            kok = Path(tmp)
            klip = kok / "egitim/v01_001"
            klip.mkdir(parents=True)
            tam = np.zeros((2, 384, 384, 3), np.uint8)
            np.save(klip / "hr.npy", tam)
            (klip / "ayar.json").write_text(json.dumps(dict(x=0, y=0, saniye=1)))
            hedef = kok / "yeni/egitim/v01_001"
            with patch("hizli.internet_clips.dusuk", return_value=(tam[:, ::3, ::3], {})) as boz:
                cevir(klip, hedef, lambda z: tam, bozma="dusuk")
            self.assertEqual(boz.call_args.args[1].random(), np.random.default_rng([143, 1, 1]).random())
            self.assertTrue((hedef / "hr.npy").samefile(klip / "hr.npy"))
            self.assertEqual(np.load(hedef / "lr.npy").shape, (2, 128, 128, 3))
