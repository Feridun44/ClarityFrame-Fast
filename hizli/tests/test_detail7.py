from pathlib import Path
import unittest

import torch

from hizli.detail5 import Detail5
from hizli.infer import yukle
from hizli.train_restore import configure, errors, restore, texture


class Detail7Test(unittest.TestCase):
    def test_temporal_context_and_training(self):
        net = Detail5(kanal=8, blok=1, ince=4, width=8, depth=1, expert_width=8)
        configure(net)
        x = torch.rand(6, 5, 3, 16, 16)
        flow = torch.zeros(6, 5, 2, 16, 16)
        with torch.no_grad():
            self.assertTrue(torch.allclose(restore(net, x, flow), net(x, flow)[:, -2:]))
            self.assertLess(texture(torch.ones_like(x[:, 0])).abs().max().item(), 1e-6)
        loss = errors(net, x, torch.rand(6, 5, 3, 48, 48), flow)
        self.assertEqual(loss.shape, (4,))
        self.assertTrue(torch.isfinite(loss).all())
        loss.mean().backward()
        self.assertIsNone(net.govde[0].weight.grad)
        for layer in [net.cikis[0], net.refine[-2], net.ince_govde[-1]]:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_core_and_flat_texture(self):
        path = Path(__file__).resolve().parents[2] / 'models'
        net, _ = yukle(path/'detay7.pt', 'cpu')
        prev, _ = yukle(path/'detay6.pt', 'cpu')
        self.assertEqual(net.detail_version, 7)
        self.assertEqual(prev.detail_version, 6)
        weights = net.state_dict()
        for key, value in prev.state_dict().items():
            if key.startswith('govde.'):
                self.assertTrue(torch.equal(weights[key], value))
        self.assertFalse(torch.equal(net.cikis[0].weight, prev.cikis[0].weight))
        with torch.no_grad():
            flat = torch.full((1, 5, 3, 36, 36), .5)
            y = restore(net, flat, torch.zeros(1, 5, 2, 36, 36))
            self.assertLess((y[..., 48:60, 48:60]*255).std((-2, -1)).max().item(), .5)
