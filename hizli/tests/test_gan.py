import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from hizli.akis import KESME
from hizli.dataset import Diziler
from hizli.degrade import internet, keskinlestir
from hizli.infer import yukle
from hizli.internet_clips import cevir
from hizli.losses import UAyirt, izgara_kaybi, titreme_kaybi
from hizli.metrics import izgara
from hizli.model import AkisliAg
from hizli.tests.test_akisli import doku, klip
from hizli.train_gan import egit


class BozmaTest(unittest.TestCase):
    def test_two_generations_lose_detail_and_repeat(self):
        k = np.stack([np.roll(doku(384), 3 * i, 1) for i in range(12)])
        temiz = np.stack([cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA) for x in k])
        a, ayar = internet(k, np.random.default_rng(1))
        b, _ = internet(k, np.random.default_rng(1))
        self.assertEqual((a.shape, a.dtype), (temiz.shape, np.uint8))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(0.02 <= ayar["bpp"] <= 0.1)
        fark = np.abs(a.astype(int) - temiz).mean()
        self.assertGreater(fark, 0.5)
        self.assertLess(fark, 25)


    def test_half_of_the_inputs_are_sharpened(self):
        k = np.stack([cv2.GaussianBlur(doku(192), (0, 0), 1)] * 2)
        self.assertGreater(keskinlestir(k, 1, 1).std(), 1.03 * k.std())
        self.assertEqual(keskinlestir(np.full_like(k, 250), 1, 1).min(), 250)  # Düz alan değişmez.
        ayarlar = [internet(k, np.random.default_rng(i))[1] for i in range(24)]
        oran = np.mean([a["keskin"] > 0 for a in ayarlar])
        self.assertTrue(0.25 < oran < 0.75)
        self.assertTrue(all(a["keskin"] == 0 or 0.3 <= a["keskin"] <= 1.2 for a in ayarlar))


class KayipTest(unittest.TestCase):
    def test_moving_error_is_free_flicker_is_not(self):
        hata = torch.rand(1, 1, 3, 48, 48)
        dizi = torch.cat([hata.roll(3 * i, -1) for i in range(3)], 1)  # LR'de kare başına 1 piksel sağa.
        akis = torch.zeros(1, 3, 2, 16, 16)
        akis[:, 1:, 0] = -1
        akis[:, 0] = KESME
        titrek = torch.rand(1, 3, 3, 48, 48)
        sakin = titreme_kaybi(dizi, akis)
        self.assertLess(sakin.item(), 0.4 * titreme_kaybi(titrek, akis).item())

    def test_wrong_motion_is_not_punished(self):
        torch.manual_seed(0)
        akis = torch.zeros(1, 2, 2, 16, 16)
        akis[:, 0] = KESME
        hata = torch.rand(1, 2, 3, 48, 48)
        lr = torch.full((1, 2, 3, 16, 16), 0.5)
        tam = titreme_kaybi(hata, akis).item()
        self.assertAlmostEqual(titreme_kaybi(hata, akis, lr).item(), tam, places=5)  # Akış doğruysa ceza aynı.
        lr[:, 1, :, :, 8:] = 0.9  # Sağ yarı önceki kareyle uyuşmuyor.
        self.assertAlmostEqual(titreme_kaybi(hata, akis, lr).item() / tam, 0.5, delta=0.07)

    def test_cut_is_ignored(self):
        akis = torch.full((1, 2, 2, 16, 16), KESME)
        self.assertLess(titreme_kaybi(torch.rand(1, 2, 3, 48, 48), akis).item(), 2e-3)

    def test_fixed_grid_costs_more_than_random_error(self):
        rasgele = torch.randn(2, 5, 3, 48, 48) * 0.03
        izli = rasgele.clone()
        izli[..., ::3] += 0.01
        self.assertEqual(izgara_kaybi(torch.full((1, 2, 3, 48, 48), 0.2)).item(), 0)
        self.assertGreater(izgara_kaybi(izli).item(), 5 * izgara_kaybi(rasgele).item())

    def test_discriminator_scores_each_pixel(self):
        self.assertEqual(UAyirt(8)(torch.rand(2, 3, 48, 48)).shape, (2, 1, 48, 48))

    def test_varsayilan_ayirt_eski_ciktiyi_verir(self):
        d = UAyirt(4).eval()
        self.assertNotIn("gauss", d.state_dict())
        x = torch.rand(2, 3, 24, 24)
        z = x * 2 - 1
        i = torch.arange(24) % 3
        yer = i[:, None] * 3 + i
        a = d.giris(torch.cat((z, *(z * (yer == j) for j in range(9))), 1))

        def buyut(v):
            return torch.nn.functional.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)

        b1 = d.in1(a)
        b2 = d.in2(b1)
        y = d.cik3(buyut(d.in3(b2))) + b2
        y = d.cik2(buyut(y)) + b1
        eski = d.son(d.cik1(buyut(y)) + a)
        self.assertTrue(torch.equal(d(x), eski))

    def test_kosul_ve_gradyan(self):
        d = UAyirt(4, kosullu=True)
        x = torch.rand(2, 3, 24, 24, requires_grad=True)
        lr = torch.rand(2, 3, 8, 8)
        with self.assertRaises(ValueError):
            d(x)
        with self.assertRaises(ValueError):
            d(x, lr=lr[:1])
        d(x.detach(), lr=lr)  # Spektral normalizasyonu başlat.
        puan = d.eval()(x, lr=lr)
        self.assertEqual(puan.shape, (2, 1, 24, 24))
        self.assertFalse(torch.equal(puan, d(x, lr=lr.flip(0))))
        puan.mean().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_discriminator_knows_the_place_in_the_3x3_block(self):
        torch.manual_seed(0)
        ayirt, x = UAyirt(8).eval(), torch.rand(1, 3, 240, 240)
        orta = (..., slice(104, 136), slice(104, 136))
        # 24, ağın adımının (8) ve bloğun (3) katıdır: puan aynen kayar. 8 kayınca yalnızca blok yeri değişir.
        fark = [(ayirt(x.roll(k, -1)) - ayirt(x).roll(k, -1))[orta].abs().max().item() for k in (24, 8)]
        self.assertLess(fark[0], 1e-5)
        self.assertGreater(fark[1], 1e-3)


class InceTest(unittest.TestCase):
    def test_refiner_starts_as_the_old_model(self):
        eski = AkisliAg(8, 1)
        torch.nn.init.normal_(eski.cikis[0].weight, std=0.02)
        yeni = AkisliAg(8, 1, ince=4)
        eksik = yeni.load_state_dict(eski.state_dict(), strict=False)
        self.assertTrue(all(k.startswith("ince_") for k in eksik.missing_keys))
        self.assertEqual(eksik.unexpected_keys, [])
        x, a = torch.rand(1, 2, 3, 24, 32), torch.zeros(1, 2, 2, 24, 32)
        self.assertTrue(torch.equal(eski(x, a), yeni(x, a)))
        self.assertNotIn("ince", eski.mimari)

    def test_grid_metric(self):
        k = doku(192)
        izli = k.astype(int)
        izli[:, ::3] += 6
        self.assertLess(izgara(k), 0.06)
        self.assertEqual(izgara(np.full_like(k, 90)), 0)
        self.assertGreater(izgara(np.clip(izli, 0, 255).astype(np.uint8)), 0.2)


class EgitimTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.kok = Path(self.tmp.name)
        for i in range(2):
            klip(self.kok / "k", f"v0{i}_000", i)
            klip(self.kok / "m", f"v0{i}_000", i + 5)
        net = AkisliAg(8, 1)
        torch.save(dict(model=net.state_dict(), mimari=net.mimari), self.kok / "ilk.pt")

    def test_two_roots_share_a_video(self):
        v = Diziler([self.kok / "k", self.kok / "m"], 1, kare=3)
        self.assertEqual([len(v.videolar[a]) for a in v.adlar], [2, 2])

    def test_resume_is_identical_and_model_loads(self):
        def calis(ad, *duraklar):
            for d in duraklar:
                egit(Diziler(self.kok / "k", 3, kare=4, boy=32), self.kok / "ilk.pt", self.kok / ad, 8,
                     dur=d, yigin=2, cihaz="cpu", kayit=4, ara=4, isinma=2, ayirt_kanal=8)
            return torch.load(self.kok / ad, weights_only=True)
        tam, iki = calis("tam.pt", 8), calis("iki.pt", 4, 8)
        for grup in ("model", "ham", "ayirt"):
            self.assertTrue(all(torch.equal(tam[grup][a], iki[grup][a]) for a in tam[grup]), grup)
        with self.assertRaises(ValueError):  # Başka kliplerle sürdürülemez.
            egit(Diziler(self.kok / "m", 3, kare=4, boy=32), self.kok / "ilk.pt", self.kok / "iki.pt", 8,
                 yigin=2, cihaz="cpu", isinma=2, ayirt_kanal=8)
        yukle(self.kok / "tam.pt", "cpu")
        yukle(self.kok / "tam-00004.pt", "cpu")


    def test_other_settings_cannot_resume(self):
        def calis(dur, **ek):
            egit(Diziler(self.kok / "k", 3, kare=4, boy=32), self.kok / "ilk.pt", self.kok / "e.pt", 4,
                 dur=dur, yigin=2, cihaz="cpu", isinma=2, ayirt_kanal=8, **ek)
        calis(2)
        for ek in (dict(gan=1.0), dict(izgara=0.0), dict(titreme=0.5), dict(guven=True)):
            with self.assertRaises(ValueError):
                calis(4, **ek)
        d = torch.load(self.kok / "e.pt", weights_only=True)
        del d["ayar"]["guven"]  # Seçenek eklenmeden önceki kayıt, kapalı sayılır.
        torch.save(d, self.kok / "e.pt")
        with self.assertRaises(ValueError):
            calis(4, guven=True)
        calis(4)
        self.assertEqual(torch.load(self.kok / "e.pt", weights_only=True)["adim"], 4)


class KlipTest(unittest.TestCase):
    def test_same_target_new_input(self):
        with tempfile.TemporaryDirectory() as t:
            kok = Path(t)
            tam = np.stack([cv2.resize(np.roll(doku(400), i, 1), (480, 432)) for i in range(32)])
            d = kok / "klip/egitim/v01_003"
            d.mkdir(parents=True)
            np.save(d / "hr.npy", tam[:, 12:396, 30:414])
            np.save(d / "lr.npy", np.zeros((32, 128, 128, 3), np.uint8))
            (d / "ayar.json").write_text(json.dumps(dict(x=10, y=4, saniye=1.5)))
            yeni = kok / "net/egitim/v01_003"
            cevir(d, yeni, lambda z: tam)
            self.assertTrue(os.path.islink(yeni / "hr.npy"))
            lr = np.load(yeni / "lr.npy")
            hedef = np.stack([cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA) for x in tam[:, 12:396, 30:414]])
            self.assertEqual(lr.shape, hedef.shape)
            self.assertLess(np.abs(lr.astype(int) - hedef).mean(), 20)
            with self.assertRaises(ValueError):  # Okunan kareler eski hedefle aynı olmalı.
                cevir(d, kok / "net/egitim/v01_004", lambda z: tam[::-1])


if __name__ == "__main__":
    unittest.main()
