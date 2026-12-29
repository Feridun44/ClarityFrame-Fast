import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from hizli import infer, motor
from hizli.model import AkisliAg


def ag(ince=4):
    torch.manual_seed(2)
    net = AkisliAg(8, 2, ince)
    for v in net.parameters():
        torch.nn.init.normal_(v, std=.05)
    net.gecmis = (None, None)
    return net.eval()


def kareler(n, h=48, w=64):
    genis = np.random.default_rng(4).integers(0, 256, (h, w + n, 3), np.uint8)
    return [genis[:, i:i + w].copy() for i in range(n)]


class Sahte:
    """Gövdeyi işlemcide çalıştırır. `bozuk`: bu çağrıda hata verir."""

    def __init__(self, net, bozuk=None):
        self.net, self.bozuk, self.cagri = net, bozuk, 0

    def __call__(self, x, h):
        self.cagri += 1
        if self.cagri == self.bozuk:
            raise RuntimeError("çip yanıt vermedi")
        with torch.inference_mode():
            return self.net.govde(torch.cat((torch.from_numpy(x), torch.from_numpy(h)), 1)).numpy()


class MotorTest(unittest.TestCase):
    def karsilastir(self, m=None, ince=4, keskin=None, n=6):
        net, k = ag(ince), kareler(n)
        eski = [infer.buyut(net, torch.float32, x, "cpu", keskin) for x in k]
        net = ag(ince)
        m = m(net)
        yeni = list(motor.akit(net, torch.float32, iter(k), "cpu", keskin, m))
        self.assertEqual(len(yeni), len(eski))
        for a, b in zip(eski, yeni):
            self.assertEqual(a.shape, b.shape)
            self.assertLessEqual(np.abs(a.astype(int) - b).max(), 1)
        return m

    def test_same_frames_in_the_same_order(self):
        for ince in (0, 4):
            for keskin in (None, (3., .4)):
                self.assertEqual(self.karsilastir(Sahte, ince, keskin).cagri, 6)

    def test_single_frame_and_empty_video(self):
        self.karsilastir(Sahte, n=1)
        self.assertEqual(list(motor.akit(ag(), torch.float32, iter([]), "cpu", None, Sahte(ag()))), [])

    def test_failure_continues_on_the_gpu_without_losing_frames(self):
        for bozuk in (1, 4):
            m = self.karsilastir(lambda net: Sahte(net, bozuk))
            self.assertEqual(m.cagri, bozuk)

    def test_wrong_results_are_not_used(self):
        class Yanlis(Sahte):
            def __call__(self, x, h):
                return super().__call__(x, h) + 1
        self.assertEqual(self.karsilastir(Yanlis).cagri, 1)

    def test_missing_package_or_short_video_uses_the_gpu(self):
        from hizli.detail5 import Detail5
        for net in (ag(), Detail5()):
            self.eksik_paket(net)

    def eksik_paket(self, net):
        with mock.patch.dict(sys.modules, {"coremltools": None}):
            self.assertIsNone(motor.kur(net, 48, 64, 1000, "mps"))
        with mock.patch.object(motor, "NeuralEngine") as n:
            self.assertIsNone(motor.kur(net, 48, 64, motor.EN_AZ_KARE - 1, "mps"))
            self.assertIsNone(motor.kur(net, 48, 64, 1000, "cpu"))
            n.assert_not_called()

    def test_models_with_their_own_step_use_the_gpu(self):
        """Kendi `adim`ı olan modelin ek katmanlarını bu yol atlardı."""
        class Ek(AkisliAg):
            def adim(self, x, akis, durum=None):
                y, durum = super().adim(x, akis, durum)
                return y + 1, durum
        with mock.patch.object(motor, "NeuralEngine") as n:
            self.assertIsNone(motor.kur(Ek(8, 2, 4), 48, 64, 1000, "mps"))
            n.assert_not_called()
            self.assertIsNotNone(motor.kur(ag(), 48, 64, 1000, "mps"))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple ekran kartı yok")
    def test_overlap_on_the_real_gpu(self):
        k = kareler(5)
        net = ag().to("mps")
        eski = [infer.buyut(net, torch.float32, x, "mps") for x in k]
        yeni = list(motor.akit(net, torch.float32, iter(k), "mps", None, Sahte(ag())))
        self.assertLessEqual(max(np.abs(a.astype(int) - b).max() for a, b in zip(eski, yeni, strict=True)), 1)

    def test_whole_video_goes_through_the_chip(self):
        from hizli.tests.test_infer import bilgi, uret
        net = ag()
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            torch.save(dict(model=net.state_dict(), mimari=net.mimari), t / "m.pt")
            uret(t / "a.mp4", "320x240")
            m = Sahte(net)
            with mock.patch.object(infer, "kur", return_value=m) as kur:
                infer.calistir(t / "a.mp4", t / "b.mp4", t / "m.pt", cihaz="cpu")
                infer.calistir(t / "a.mp4", t / "c.mp4", t / "m.pt", cihaz="cpu", cip=False)
                infer.calistir(t / "a.mp4", t / "d.mp4", t / "m.pt", cihaz="cpu", doku=True)
                infer.calistir(t / "a.mp4", t / "e.mp4", t / "m.pt", cihaz="cpu", doku=True, cip=False)
            self.assertEqual(kur.call_count, 2)
            self.assertEqual(m.cagri, 20)
            self.assertAlmostEqual(kur.call_args.args[3], 10, delta=1)
            for ad in "bcde":
                self.assertEqual({x["codec_type"]: x["nb_read_frames"] for x in bilgi(t / f"{ad}.mp4")}["video"], "10")

    @unittest.skipUnless(sys.platform == "darwin" and importlib.util.find_spec("coremltools"), "coremltools yok")
    def test_real_chip_matches(self):
        self.karsilastir(lambda net: motor.NeuralEngine(net, 48, 64))


if __name__ == "__main__":
    unittest.main()
