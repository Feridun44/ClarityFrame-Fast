"""Eğitimi sürdürürken kayıt uyumu."""

from types import SimpleNamespace
import unittest

from hizli.train_akisli import _ayar, _denetle


class Kayit(unittest.TestCase):
    def test_oran_degismez(self):
        veri = SimpleNamespace(kare=10, boy=64, oran=None)
        eski = dict(mimari={}, toplam=20, ayar=[10, 64, 4])
        _denetle(eski, {}, 20, _ayar(veri, 4), "eski.pt")
        veri.oran = [.25, .75]
        yeni = dict(eski, ayar=_ayar(veri, 4))
        self.assertEqual(yeni["ayar"], [10, 64, 4, [.25, .75]])
        with self.assertRaises(ValueError):
            _denetle(eski, {}, 20, _ayar(veri, 4), "eski.pt")
        for veri.oran in (None, [.75, .25]):
            with self.assertRaises(ValueError):
                _denetle(yeni, {}, 20, _ayar(veri, 4), "yeni.pt")
