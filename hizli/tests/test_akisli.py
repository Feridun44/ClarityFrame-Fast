import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from hizli.akis import KESME, akis_bul
from hizli.dataset import Diziler
from hizli.infer import buyut, yukle
from hizli.model import AkisliAg, hizala
from hizli.train_akisli import egit, genislet


def doku(boy=200, tohum=0):
    a = np.random.default_rng(tohum).integers(0, 256, (boy, boy, 3), dtype=np.uint8)
    return cv2.normalize(cv2.GaussianBlur(a, (0, 0), 2), None, 60, 190, cv2.NORM_MINMAX)


def kayan(n=6, boy=128, adim=2, tohum=0):
    """Her karede içeriği sola ve yukarı kayan dizi."""
    a = doku(boy + adim * n, tohum)
    return np.stack([a[adim * i:adim * i + boy, adim * i:adim * i + boy] for i in range(n)])


def tensor(k):
    return torch.from_numpy(np.asarray(k).copy()).movedim(-1, -3).float() / 255


def klip(kok, ad, tohum=0):
    d = Path(kok) / ad
    d.mkdir(parents=True)
    hr = np.stack([cv2.resize(k, (384, 384), interpolation=cv2.INTER_CUBIC) for k in kayan(16, tohum=tohum)])
    np.save(d / "hr.npy", hr)
    np.save(d / "lr.npy", np.stack([cv2.resize(k, (128, 128), interpolation=cv2.INTER_AREA) for k in hr]))


class AkisTest(unittest.TestCase):
    def test_flow_aligns_previous_frame(self):
        a, b = kayan(2, adim=3)
        akis = akis_bul(b, a)
        h = hizala(tensor(a)[None], torch.from_numpy(akis).movedim(-1, 0)[None])[0]
        ic = (slice(None), slice(12, -12), slice(12, -12))
        once = (tensor(a) - tensor(b))[ic].abs().mean()
        self.assertLess((h - tensor(b))[ic].abs().mean(), 0.2 * once)

    def test_fast_motion_is_not_a_cut(self):
        k = np.stack([cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX) for x in kayan(2, adim=3)])
        self.assertGreater(cv2.absdiff(*k).mean(), 18)
        self.assertFalse((akis_bul(k[1], k[0]) == KESME).any())
        # Dokulu, ama ilgisiz iki kare kesmedir.
        baska = cv2.normalize(doku(128, 9), None, 0, 255, cv2.NORM_MINMAX)
        self.assertTrue((akis_bul(baska, k[0]) == KESME).all())

    def test_cut_and_first_frame_drop_state(self):
        a, b = np.zeros((64, 64, 3), np.uint8), np.full((64, 64, 3), 200, np.uint8)
        for akis in (akis_bul(b, a), akis_bul(b, None)):
            self.assertTrue((akis == KESME).all())
            h = hizala(torch.ones(1, 4, 64, 64), torch.from_numpy(akis).movedim(-1, 0)[None])
            self.assertEqual(h.abs().max().item(), 0)


class ModelTest(unittest.TestCase):
    def test_untrained_is_bicubic(self):
        x = torch.rand(1, 3, 3, 24, 32)
        y = AkisliAg(8, 1)(x, torch.zeros(1, 3, 2, 24, 32))
        beklenen = F.interpolate(x[0], scale_factor=3, mode="bicubic", align_corners=False)
        self.assertTrue(torch.allclose(y[0], beklenen, atol=1e-6))

    def test_streaming_matches_sequence_and_resets(self):
        with tempfile.TemporaryDirectory() as t:
            net = AkisliAg(8, 1)
            torch.nn.init.normal_(net.cikis[0].weight, std=0.02)
            torch.save(dict(model=net.state_dict(), mimari=net.mimari), Path(t) / "m.pt")
            k = kayan(4)
            ag, tip = yukle(Path(t) / "m.pt", "cpu")
            akan = [buyut(ag, tip, x, "cpu") for x in k]
            akis = np.stack([akis_bul(x, o) for x, o in zip(k, [None, *k])])
            y = net(tensor(k)[None], torch.from_numpy(akis).movedim(-1, 1)[None])[0]
            y = (y.clamp(0, 1) * 255).round().byte().movedim(1, -1).numpy()
            self.assertLessEqual(np.abs(y.astype(int) - np.stack(akan)).max(), 1)
            # Geçmiş kullanılıyor, ama kesmeden sonra taşınmıyor.
            yeni = yukle(Path(t) / "m.pt", "cpu")[0]
            self.assertFalse(np.array_equal(akan[3], buyut(yeni, tip, k[3], "cpu")))
            buyut(ag, tip, np.zeros_like(k[0]), "cpu")
            yeni = yukle(Path(t) / "m.pt", "cpu")[0]
            self.assertTrue(np.array_equal(buyut(ag, tip, k[0], "cpu"), buyut(yeni, tip, k[0], "cpu")))


class EgitimTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kok = Path(self.tmp.name)
        for i in range(2):
            klip(self.kok / "k", f"v0{i}_000", i)

    def test_flow_follows_flips(self):
        lr, hr, akis = Diziler(self.kok / "k", 1, kare=5, boy=64).yigin(16)
        self.assertEqual((lr.shape, hr.shape, akis.shape),
                         ((16, 5, 3, 64, 64), (16, 5, 3, 192, 192), (16, 5, 2, 64, 64)))
        self.assertTrue((akis[:, 0] == KESME).all())
        self.assertLess((F.avg_pool2d(hr.flatten(0, 1), 3) - lr.flatten(0, 1)).abs().mean(), 0.01)
        h = hizala(lr[:, 1], akis[:, 2])
        for i in range(16):  # Çevrilen ve çevrilmeyen her örnek hizalanmalı.
            ic = (i, slice(None), slice(8, -8), slice(8, -8))
            self.assertLess((h[ic] - lr[:, 2][ic]).abs().mean(), 0.4 * (lr[:, 1][ic] - lr[:, 2][ic]).abs().mean())

    def test_deeper_model_starts_as_the_old_one(self):
        eski = AkisliAg(8, 1)
        torch.nn.init.normal_(eski.cikis[0].weight, std=0.01)
        torch.save(dict(model=eski.state_dict(), mimari=eski.mimari), self.kok / "eski.pt")
        ag = genislet(self.kok / "eski.pt", 8, 3)
        lr, akis = torch.rand(1, 3, 3, 32, 32), torch.zeros(1, 3, 2, 32, 32)
        self.assertEqual(ag.mimari, dict(kanal=8, blok=3))
        self.assertTrue(torch.allclose(ag(lr, akis), eski(lr, akis), atol=1e-6))
        with self.assertRaises(ValueError):
            genislet(self.kok / "eski.pt", 16, 3)
        # Kısa eğitim eski modelin yakınında başlar, sıfırdan değil.
        egit(Diziler(self.kok / "k", 3, kare=3, boy=32), self.kok / "derin.pt", 1, kanal=8, blok=3, yigin=2,
             cihaz="cpu", hiz=1e-6, basla=self.kok / "eski.pt")
        son = torch.load(self.kok / "derin.pt", weights_only=True)["model"]
        self.assertTrue(torch.allclose(son["cikis.0.weight"], eski.cikis[0].weight, atol=1e-4))

    def test_deepening_keeps_the_fine_branch(self):
        torch.manual_seed(3)
        eski = AkisliAg(8, 1, ince=4)
        for v in eski.parameters():
            torch.nn.init.normal_(v, std=.05)
        torch.save(dict(model=eski.state_dict(), mimari=eski.mimari), self.kok / "ince.pt")
        lr, akis = torch.rand(1, 3, 3, 16, 16), torch.zeros(1, 3, 2, 16, 16)
        for blok in (1, 2):
            yeni = genislet(self.kok / "ince.pt", 8, blok)
            self.assertEqual(yeni.mimari, dict(kanal=8, blok=blok, ince=4))
            self.assertTrue(torch.allclose(yeni(lr, akis), eski(lr, akis), atol=1e-6))

    def test_loss_falls_and_resume_is_identical(self):
        def calis(ad, *duraklar):
            for d in duraklar:
                k = egit(Diziler(self.kok / "k", 3, kare=3, boy=32), self.kok / ad, 24, dur=d,
                         kanal=8, blok=1, yigin=2, cihaz="cpu", kayit=8)
            return k, torch.load(self.kok / ad, weights_only=True)
        k, tam = calis("tam.pt", 24)
        self.assertLess(np.mean(k[-6:]), np.mean(k[:6]))
        _, iki = calis("iki.pt", 8, 24)
        self.assertEqual(iki["adim"], 24)
        with self.assertRaises(ValueError):  # Başka dizi boyuyla sürdürülemez.
            egit(Diziler(self.kok / "k", 3, kare=4, boy=32), self.kok / "iki.pt", 24,
                 kanal=8, blok=1, yigin=2, cihaz="cpu")
        self.assertTrue(all(torch.equal(tam["model"][a], iki["model"][a]) for a in tam["model"]))


if __name__ == "__main__":
    unittest.main()
