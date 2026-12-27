import unittest
from pathlib import Path

import torch

from hizli.detail4 import Detail4
from hizli.infer import yukle
from hizli.model import AkisliAg


class Detail4Test(unittest.TestCase):
    def test_identity_before_training(self):
        net = Detail4(kanal=8, blok=1, ince=4, width=8, depth=1)
        image = torch.rand(1, 3, 14, 15)
        flow = torch.zeros(1, 2, 14, 15)
        before, state = AkisliAg.adim(net, image, flow)
        after, updated = net.adim(image, flow)
        self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.equal(state, updated))

    def test_released_weights(self):
        folder = Path(__file__).resolve().parents[2] / 'models'
        net, _ = yukle(folder / 'detay4.pt', 'cpu')
        base, _ = yukle(folder / 'detay3.pt', 'cpu')
        self.assertIsInstance(net, Detail4)
        for key, weight in base.state_dict().items():
            self.assertTrue(torch.equal(net.state_dict()[key], weight), key)
        self.assertGreater(sum(p.numel() for p in net.parameters()),
                           1.35 * sum(p.numel() for p in base.parameters()))
        with torch.no_grad():
            flow = torch.zeros(1, 2, 36, 36)
            flat = torch.full((1, 3, 36, 36), .5)
            state = None
            for _ in range(5):
                out, state = net.adim(flat, flow, state)
            self.assertLess((255*out[...,48:60,48:60]).std((2,3)).max().item(), .1)
            x = torch.rand_like(flat)
            y, s = net.adim(x, flow, state)
            ref, t = base.adim(x, flow, state)
            self.assertTrue(torch.equal(s,t))
            self.assertGreater((y-ref).abs().max().item(), 0)
            self.assertLess((y-ref).abs().max().item(), .05)
