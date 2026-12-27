"""Klasör ağırlıkları ve eski örnekleme sırası."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from hizli.akis import KESME
from hizli.dataset import Diziler, Parcalar


class Oran(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kok = [Path(tmp.name) / ad for ad in ("eski", "yeni")]
        for i, adlar in enumerate((["a_000", "a_001", "b_000"], ["a_000"])):
            for j, ad in enumerate(adlar):
                d = self.kok[i] / ad
                d.mkdir(parents=True)
                for dosya in ("lr", "hr", "akis"):
                    np.save(d / dosya, np.array([3*i+j]))

    def test_klasor_video_klip(self):
        for sinif in (Parcalar, Diziler):
            veri = sinif(self.kok, 42, oran=[1, 3])
            sayi = np.bincount([veri.sec()[1][0][0] for _ in range(6000)])
            np.testing.assert_allclose(sayi / 6000, [.0625, .0625, .125, .75], atol=.02)

    def test_eski_sira(self):
        for sinif in (Parcalar, Diziler):
            veri = sinif(self.kok, 11, oran=None)
            rng = np.random.default_rng(11)
            for _ in range(100):
                ad = ["a", "b"][rng.integers(2)]
                klipler = [0, 1, 3] if ad == "a" else [2]
                secilen, klip = veri.sec()
                self.assertEqual((secilen, klip[0][0]), (ad, klipler[rng.integers(len(klipler))]))
            self.assertEqual(veri.rng.bit_generator.state, rng.bit_generator.state)

    def test_gecersiz_oran(self):
        for oran in ([1], [0, 1], [-1, 2], [1, np.nan], [np.inf, 1]):
            with self.assertRaises(ValueError):
                Parcalar(self.kok, 0, oran=oran)


class Aday(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kok = Path(tmp.name)
        klip = self.kok / "v01_000"
        klip.mkdir()
        rng = np.random.default_rng(5)
        self.lr = rng.integers(256, size=(6, 12, 32, 3), dtype=np.uint8)
        self.hr = rng.integers(256, size=(6, 36, 96, 3), dtype=np.uint8)
        self.hr[:, :, :48] = 128
        self.akis = rng.normal(size=(6, 12, 32, 2)).astype(np.float32)
        for ad in ("lr", "hr", "akis"):
            np.save(klip / ad, getattr(self, ad))

    def test_tek_aday_eski_yigin(self):
        veri = Diziler(self.kok, 2, kare=3, boy=8, aday=1)
        lr, hr, akis = veri.yigin(3)
        # Eski seçim sırası: zaman, satır, sütun, yatay yön.
        for i, (t, y, x, yon) in enumerate(((3, 1, 2, 1), (1, 2, 2, 1), (3, 3, 24, -1))):
            p = self.lr[t:t+3, y:y+8, x:x+8][:, :, ::yon]
            q = self.hr[t:t+3, 3*y:3*y+24, 3*x:3*x+24][:, :, ::yon]
            a = self.akis[t:t+3, y:y+8, x:x+8][:, :, ::yon] * np.float32([yon, 1])
            a[0] = KESME
            for gercek, hedef in ((lr, p.astype("f")/255), (hr, q.astype("f")/255), (akis, a)):
                np.testing.assert_array_equal(gercek[i], hedef.transpose(0, 3, 1, 2))
        self.assertEqual(veri.rng.random(), .2749693679060381)

    def test_yalniz_ikinci_dokulu(self):
        def sec(aday):
            return Diziler(self.kok, 2, kare=3, boy=8, aday=aday).yigin(2)

        eski, yeni = sec(1), sec(8)
        for a, b, c in zip(eski, yeni, sec(8)):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(b, c)
        self.assertEqual(np.asarray(eski[1]).std().round(6), 0)
        self.assertGreater(np.asarray(yeni[1][1]).std(), .25)

    def test_gecersiz_aday(self):
        for aday in (0, -1, 1.5, True, "8"):
            with self.assertRaises(ValueError):
                Diziler(self.kok, 2, aday=aday)
