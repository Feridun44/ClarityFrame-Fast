"""Klasör ağırlıkları ve eski örnekleme sırası."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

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
