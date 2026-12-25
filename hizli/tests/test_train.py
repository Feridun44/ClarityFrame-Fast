import json
import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from hizli.dataset import Parcalar
from hizli.losses import VGGKaybi, agirlik_yukle
from hizli.model import HizliAg
from hizli.train import egit

VGG = Path("veri/agirlik/vgg16-397923af.pth")


def klip(kok, ad, deger=None):
    """HR her pikselde konumunu taşır, LR tam 3x3 hücre merkezleridir."""
    d = Path(kok) / ad
    d.mkdir(parents=True)
    yy, xx = np.mgrid[:384, :384]
    hr = np.stack([yy // 2, xx // 2, np.full_like(yy, 7 if deger is None else deger)], -1)
    hr = np.repeat(hr[None].astype("uint8"), 32, 0)
    np.save(d / "hr.npy", hr)
    np.save(d / "lr.npy", hr[:, 1::3, 1::3])
    (d / "ayar.json").write_text(json.dumps({}))


class DatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_shapes_and_alignment(self):
        klip(self.tmp.name, "v01_000")
        lr, hr = Parcalar(self.tmp.name, 1).yigin(8)
        self.assertEqual(lr.shape, (8, 3, 64, 64))
        self.assertEqual(hr.shape, (8, 3, 192, 192))
        self.assertEqual(lr.dtype, torch.float32)
        self.assertLessEqual(hr.max().item(), 1)
        # Çevrilen parçalar dahil, LR pikseli HR hücresinin merkezidir.
        self.assertTrue(torch.equal(lr, hr[:, :, 1::3, 1::3]))
        hr = Parcalar(self.tmp.name, 1).yigin(64)[1]
        yon = hr[:, 1, 0, -1] > hr[:, 1, 0, 0]
        self.assertTrue(yon.any() and not yon.all())

    def test_videos_are_balanced(self):
        for i in range(5):
            klip(self.tmp.name, f"v01_{i:03d}", 10)
        klip(self.tmp.name, "v02_000", 200)
        data = Parcalar(self.tmp.name, 2)
        n = Counter(data.sec()[0] for _ in range(4000))
        for video in ("v01", "v02"):
            self.assertLess(abs(n[video] / 2000 - 1), 0.2)


@unittest.skipUnless(VGG.exists(), "VGG16 ağırlığı yok")
class LossTest(unittest.TestCase):
    def test_vgg(self):
        loss = VGGKaybi(VGG)
        a = torch.rand(1, 3, 64, 64, requires_grad=True)
        self.assertEqual(loss(a, a.detach()).item(), 0)
        loss(a, torch.rand(1, 3, 64, 64)).backward()
        self.assertGreater(a.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in loss.parameters()))
        # Tam çözünürlüklü katman, piksel ızgarası kusurunu görebilmek için gerekli.
        self.assertEqual([f.shape[-1] for f in loss.ozellik(torch.rand(1, 3, 64, 64))], [64, 32, 16])

    def test_gan_stage_runs_and_resumes(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a.pt", Path(t) / "b.pt"
            egit(Yapay(), "l1", 2, a, cihaz="cpu")
            egit(Yapay(), "gan", 2, b, basla=a, vgg=VGG, cihaz="cpu")
            egit(Yapay(), "gan", 2, b, basla=b, vgg=VGG, cihaz="cpu")
            d = torch.load(b, weights_only=True)
            self.assertEqual((d["adim"], d["asama"]), (6, "gan"))
            HizliAg().load_state_dict(d["model"])
            # Kaydedilen model, eğitilen ağırlıkların hareketli ortalamasıdır.
            self.assertTrue(any(not torch.equal(d["model"][k], d["ham"][k]) for k in d["model"]))


class Zararli:
    def __reduce__(self):
        return print, ("çalıştı",)


class LoaderTest(unittest.TestCase):
    def test_rejects_code_in_weights(self):
        with tempfile.TemporaryDirectory() as t:
            for yeni in (False, True):
                yol = Path(t) / f"{yeni}.pth"
                torch.save({"a": Zararli()}, yol, _use_new_zipfile_serialization=yeni)
                with self.assertRaises(pickle.UnpicklingError):
                    agirlik_yukle(yol)


class Yapay:
    def __init__(self, bozuk=False):
        self.rng = torch.Generator().manual_seed(0)
        self.bozuk = bozuk

    def yigin(self, n):
        hr = torch.rand(n, 3, 48, 48, generator=self.rng) * 0.2 + 0.6
        lr = torch.nn.functional.avg_pool2d(hr, 3) * 0.5
        return lr * float("nan") if self.bozuk else lr, hr


class TrainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.yol = Path(self.tmp.name) / "a.pt"

    def test_loss_falls(self):
        k = egit(Yapay(), "l1", 30, self.yol, cihaz="cpu")
        self.assertLess(np.mean(k[-5:]), np.mean(k[:5]))

    def test_resume_counts_steps(self):
        egit(Yapay(), "l1", 10, self.yol, cihaz="cpu")
        son = Path(self.tmp.name) / "b.pt"
        egit(Yapay(), "l1devam", 10, son, basla=self.yol, cihaz="cpu")
        d = torch.load(son, weights_only=True)
        self.assertEqual((d["adim"], d["asama"]), (20, "l1devam"))

    def test_interrupted_run_sees_same_patches(self):
        def veri():
            return Parcalar(self.tmp.name + "/k", 5)
        klip(self.tmp.name + "/k", "v01_000")
        klip(self.tmp.name + "/k", "v02_000", 90)
        tam, yari = Path(self.tmp.name) / "tam.pt", Path(self.tmp.name) / "yari.pt"
        egit(veri(), "l1", 4, tam, cihaz="cpu", yigin=2)
        egit(veri(), "l1", 2, yari, cihaz="cpu", yigin=2)
        egit(veri(), "l1", 2, yari, basla=yari, cihaz="cpu", yigin=2)
        a, b = (torch.load(p, weights_only=True)["model"] for p in (tam, yari))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_nan_stops_and_keeps_last_good(self):
        egit(Yapay(), "l1", 3, self.yol, cihaz="cpu")
        once = self.yol.read_bytes()
        with self.assertRaises(FloatingPointError):
            egit(Yapay(True), "l1", 3, self.yol, basla=self.yol, cihaz="cpu")
        self.assertEqual(self.yol.read_bytes(), once)


if __name__ == "__main__":
    unittest.main()
