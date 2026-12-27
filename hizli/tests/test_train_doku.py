from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from hizli.dataset import Diziler
from hizli.harman import harman
from hizli.losses import UAyirt
from hizli.model import AkisliAg
from hizli.train import kaydet
from hizli.train_doku import AGIRLIK_UST, _adim, _agirlik, doku_kaybi, egit


def oku(yol):
    return torch.load(yol, map_location="cpu", weights_only=True)


class Doku(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kok = Path(tmp.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(9)
        self.a = AkisliAg(4, 1)
        torch.nn.init.normal_(self.a.son_katman.weight, std=.02)
        self.basla = self.kok / "a.pt"
        kaydet(self.basla, mimari=self.a.mimari, model=self.a.state_dict())

    def test_yalniz_temiz(self):
        ayirt = UAyirt(4).requires_grad_(False)
        y = torch.rand(4, 3, 3, 24, 24, requires_grad=True)
        hr = torch.rand_like(y, requires_grad=True)
        ayirt(y[0].detach())
        for kayip in doku_kaybi(ayirt.eval(), y, hr, [0, 2]):
            g, hedef = torch.autograd.grad(kayip, (y, hr), retain_graph=True, allow_unused=True)
            self.assertIsNone(hedef)
            self.assertGreater(g[:2].abs().sum().item(), 0)
            self.assertEqual(g[2:].count_nonzero().item(), 0)

    def test_kosul_kare_sirasi(self):
        d = UAyirt(4, kosullu=True)
        lr = torch.rand(4, 4, 3, 8, 8)
        hr = torch.rand(4, 4, 3, 24, 24)
        akis = torch.zeros(4, 4, 2, 8, 8)
        with torch.no_grad():
            y = self.a(lr, akis)
        gorulen = []

        def izle(modul, args, kwargs):
            gorulen.append((args[0].detach(), kwargs["lr"]))

        d.register_forward_pre_hook(izle, with_kwargs=True)
        _adim(self.a, d, torch.optim.Adam(self.a.parameters()), torch.optim.Adam(d.parameters()),
              (lr, hr, akis), [3, 0, 2], 1., kosullu=True)
        self.assertEqual(len(gorulen), 4)
        for (kare, kosul), beklenen in zip(gorulen, (hr, y, hr, y)):
            self.assertEqual(kosul.shape, (6, 3, 8, 8))
            for j, (n, t) in enumerate(((0, 3), (0, 0), (0, 2), (1, 3), (1, 0), (1, 2))):
                self.assertTrue(torch.equal(kosul[j], lr[n, t]))
                self.assertTrue(torch.equal(kare[j], beklenen[n, t]))

    def test_agirlik_tavani(self):
        # Ayırt edici çökünce GAN gradyanı sıfıra iner; ağırlık sınırsız büyümemeli.
        w = self.a.govde[-1].govde[-1].weight
        self.assertLess(_agirlik(w.sum(), w.sum() * 100, self.a, 1.).item(), .011)
        self.assertAlmostEqual(_agirlik(w.sum(), w.sum() * 1e-6, self.a, 1.).item(), AGIRLIK_UST, places=6)

    def test_gecersiz_agirlik(self):
        for ad in ("gan", "esleme", "hiz"):
            for deger in (-1., float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, "--" + ad):
                    egit([], self.basla, self.kok / "yok.pt", **{ad: deger})

    def test_devam(self):
        rng = np.random.default_rng(19)
        for i in range(3):
            klip = self.kok / str(i) / "v01_000"
            klip.mkdir(parents=True)
            for ad, boy in (("lr", 12), ("hr", 36)):
                np.save(klip / f"{ad}.npy", rng.integers(0, 256, (5, boy, boy, 3), dtype=np.uint8))
            np.save(klip / "akis.npy", np.zeros((5, 12, 12, 2), np.float16))

        def calis(ad, dur=None, artis=2, kosullu=False, aday=1):
            veri = [Diziler(self.kok / str(i), i, kare=3, boy=8, aday=aday if i == 0 else 1)
                    for i in range(3)]
            return egit(veri, self.basla, self.kok / ad, adim=4, dur=dur, cihaz="cpu",
                        isinma=1, artis=artis, ince=2, ayirt_kanal=4, kayit=2, ara=2, kosullu=kosullu)

        tam = calis("tam.pt")
        self.assertEqual(tam[0][5], 0)
        self.assertGreater(tam[1][5], 0)
        ilk = calis("iki.pt", 2)
        with self.assertRaisesRegex(ValueError, "başka ayar"):
            calis("iki.pt", artis=3)
        self.assertEqual(tam, ilk + calis("iki.pt"))
        a, b = (oku(self.kok / ad) for ad in ("tam.pt", "iki.pt"))
        self.assertNotIn("kosullu", a["ayar"])
        self.assertNotIn("aday", a["ayar"])
        self.assertEqual(a["rng"], b["rng"])
        for ad in ("model", "ham", "ayirt"):
            for k, v in a[ad].items():
                self.assertTrue(torch.equal(v, b[ad][k]), k)
        self.assertTrue((self.kok / "iki-00002.pt").is_file())

        calis("dokulu.pt", 2, aday=8)
        self.assertEqual(oku(self.kok / "dokulu.pt")["ayar"]["aday"], 8)
        with self.assertRaisesRegex(ValueError, "başka ayar"):
            calis("dokulu.pt", aday=1)

        tam = calis("kosullu.pt", kosullu=True)
        ilk = calis("ara.pt", 2, kosullu=True)
        self.assertTrue(oku(self.kok / "ara.pt")["ayar"]["kosullu"])
        with self.assertRaisesRegex(ValueError, "başka ayar"):
            calis("ara.pt")
        with self.assertRaisesRegex(ValueError, "başka ayar"):
            calis("iki.pt", kosullu=True)
        self.assertEqual(tam, ilk + calis("ara.pt", kosullu=True))

    @torch.no_grad()
    def test_harman_uclari(self):
        b = AkisliAg(4, 1, ince=2)
        torch.nn.init.normal_(b.son_katman.weight, std=.05)
        son = self.kok / "b.pt"
        kaydet(son, mimari=b.mimari, model=b.state_dict())
        lr, akis = torch.rand(1, 3, 3, 8, 8), torch.zeros(1, 3, 2, 8, 8)
        for oran, hedef in ((0, self.a), (1, b)):
            yol = self.kok / f"{oran}.pt"
            harman(self.basla, son, oran, yol)
            d = oku(yol)
            net = AkisliAg(**d["mimari"])
            net.load_state_dict(d["model"])
            self.assertTrue(torch.equal(net(lr, akis), hedef(lr, akis)))
