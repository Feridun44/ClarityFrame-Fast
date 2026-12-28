import unittest
from unittest.mock import patch

import numpy as np
import torch

from hizli.infer import akisli_kareler, buyut
from hizli.model import AkisliAg
from hizli.motor import akit


class ParalelTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            self.net = AkisliAg(kanal=4, blok=1).eval()
            # Sıfır çıkış katmanı, hizalama hatalarını gizler.
            torch.nn.init.normal_(self.net.cikis[0].weight, std=.03)
        a = np.random.default_rng(12).integers(0, 110, (48, 64, 3), dtype=np.uint8)
        self.frames = [a, np.roll(a, 2, axis=1), 255-a, 255-a]

    def test_kareler(self):
        for n in (0, 1, 4):
            with self.subTest(n=n):
                def run(paralel):
                    self.net.gecmis = None, None
                    return [buyut(self.net, torch.float32, k, 'cpu', (1., .4), akis)
                            for k, akis in akisli_kareler(self.frames[:n], paralel)]
                ref, out = run(False), run(True)
                self.assertEqual(len(out), n)
                for x, y in zip(ref, out, strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_motor_yedek_yol(self):
        def hata(*args):
            raise RuntimeError('test')
        args = ('cpu', None, hata)
        a = list(akit(self.net, torch.float32, self.frames, *args))
        b = list(akit(self.net, torch.float32, akisli_kareler(self.frames, True), *args, cift=True))
        self.assertEqual(len(b), len(self.frames))
        np.testing.assert_array_equal(a, b)

    def test_hata_kaybolmaz(self):
        with patch('hizli.infer.akis_bul', side_effect=ValueError('akış')):
            with self.assertRaisesRegex(ValueError, 'akış'):
                list(akisli_kareler(self.frames, True))

    def test_onizleme_tam_islemle_ayni(self):
        from hizli.infer import onizleme_sonu

        for n in (1, 4):
            for keskin in (None, (1., .4)):
                self.net.gecmis = None, None
                for k in self.frames[:n]:
                    ref = buyut(self.net, torch.float32, k, 'cpu', keskin)
                pairs = akisli_kareler(self.frames[:n], True)
                with patch.object(self.net, 'son', wraps=self.net.son) as son:
                    out = onizleme_sonu(self.net, torch.float32, pairs, 'cpu', keskin)
                    self.assertEqual(son.call_count, 1)
                np.testing.assert_array_equal(out, ref)
        with self.assertRaises(ValueError):
            onizleme_sonu(self.net, torch.float32, [], 'cpu', None)
