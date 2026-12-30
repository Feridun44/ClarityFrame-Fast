import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hizli.akis import KESME, akis_bul
from hizli.degrade import bulandir, hareket
from hizli.iki_yon import IkiYonluAg, IkiYonluDiziler, baslat, frekans_kaybi
from hizli.model import AkisliAg


def eski_ag():
    torch.manual_seed(3)
    net = AkisliAg(8, 2, 4)
    for v in net.parameters():
        torch.nn.init.normal_(v, std=.05)
    return net


def kayan(n=6, h=48, w=48, hiz=2):
    genis = np.random.default_rng(1).integers(0, 256, (h // 6, (w + n * hiz) // 6 + 1, 3), np.uint8)
    genis = genis.repeat(6, 0).repeat(6, 1)
    return np.stack([genis[:, hiz * i:hiz * i + w] for i in range(n)])


class IkiYonTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.kok = Path(t.name)
        self.eski = eski_ag()
        torch.save(dict(model=self.eski.state_dict(), mimari=self.eski.mimari), self.kok / "e.pt")
        self.lr = torch.rand(1, 5, 3, 16, 16)
        self.akis = torch.zeros(1, 5, 4, 16, 16)
        self.akis[:, 0, :2] = KESME
        self.akis[:, -1, 2:] = KESME

    def test_starts_equal_to_the_old_model(self):
        with torch.no_grad():
            a = self.eski(self.lr, self.akis[:, :, :2])
            b = baslat(self.kok / "e.pt")(self.lr, self.akis)
        torch.testing.assert_close(a, b)

    def test_future_frames_reach_the_output(self):
        net = baslat(self.kok / "e.pt")
        torch.nn.init.normal_(net.govde[0].weight, std=.05)
        lr = self.lr.clone()
        lr[:, 4] += .5
        with torch.no_grad():
            fark = (net(lr, self.akis) - net(self.lr, self.akis)).abs().amax((0, 2, 3, 4))
            self.akis[:, 1, 2:] = KESME  # 1. ile 2. kare arasında sahne kesmesi
            kesik = (net(lr, self.akis) - net(self.lr, self.akis)).abs().amax((0, 2, 3, 4))
        self.assertTrue((fark > 0).all())
        self.assertEqual(kesik[:2].tolist(), [0, 0])

    def test_backward_branch_learns(self):
        net = baslat(self.kok / "e.pt")
        opt = torch.optim.SGD(net.parameters(), .1)
        for _ in range(2):
            opt.zero_grad()
            (net(self.lr, self.akis) - .3).square().mean().backward()
            opt.step()
        self.assertGreater(net.geri[0].weight.grad.abs().sum().item(), 0)

    def test_reload(self):
        net = baslat(self.kok / "e.pt")
        yeni = IkiYonluAg(**net.mimari)
        yeni.load_state_dict(net.state_dict())

    def test_dataset_flows_in_both_directions(self):
        hr = kayan(12, 384, 384, 6)
        lr = hr[:, 1::3, 1::3]
        d = self.kok / "k/v01_000"
        d.mkdir(parents=True)
        np.save(d / "lr.npy", lr)
        np.save(d / "hr.npy", hr)
        x, y, a = IkiYonluDiziler(self.kok / "k", 0, 6).yigin(3)
        self.assertEqual((x.shape, y.shape, a.shape), ((3, 6, 3, 64, 64), (3, 6, 3, 192, 192), (3, 6, 4, 64, 64)))
        self.assertTrue((a[:, 0, :2] == KESME).all() and (a[:, -1, 2:] == KESME).all())
        # Sahne 2 piksel kayıyor: iki akış ters yönlü, aynalansa bile.
        g, i = a[:, 1:-1, 0].median(-1)[0].median(-1)[0], a[:, 1:-1, 2].median(-1)[0].median(-1)[0]
        torch.testing.assert_close(g.abs(), torch.full_like(g, 2.), atol=.3, rtol=0)
        torch.testing.assert_close(g, -i, atol=.6, rtol=0)  # iki akışın payı

    def test_frequency_loss(self):
        a = torch.rand(1, 2, 3, 24, 24, requires_grad=True)
        self.assertEqual(frekans_kaybi(a, a.detach()).item(), 0)
        frekans_kaybi(a, torch.rand_like(a)).backward()
        self.assertTrue(torch.isfinite(a.grad).all())


class HareketTest(unittest.TestCase):
    def test_blur_follows_motion(self):
        k = kayan(4, 96, 96, 6)
        b = bulandir(k, 1.)
        yatay = lambda x: np.abs(np.diff(x[1].astype(int), axis=1)).max(1).mean()
        dikey = lambda x: np.abs(np.diff(x[1].astype(int), axis=0)).mean()
        self.assertLess(yatay(b), .8 * yatay(k))
        self.assertGreater(dikey(b), .7 * dikey(k))
        durgun = np.repeat(k[:1], 4, 0)
        self.assertLessEqual(np.abs(bulandir(durgun, 1.).astype(int) - durgun).max(), 2)

    def test_degradation_shape_and_repeatability(self):
        k = kayan(8, 192, 192, 3)
        a, ayar = hareket(k, np.random.default_rng(5))
        b, _ = hareket(k, np.random.default_rng(5))
        self.assertEqual(a.shape, (8, 64, 64, 3))
        np.testing.assert_array_equal(a, b)
        self.assertLessEqual({"obturator", "gurultu"}, set(ayar))


if __name__ == "__main__":
    unittest.main()
