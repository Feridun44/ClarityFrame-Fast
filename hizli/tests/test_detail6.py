from pathlib import Path
import unittest

import torch

from hizli.detail5 import Detail5
from hizli.infer import yukle
from hizli.train_joint import joint_error


class Detail6Test(unittest.TestCase):
    def test_final_error_reaches_all_experts(self):
        net = Detail5(kanal=8, blok=1, ince=4, width=8, depth=1, expert_width=8)
        features = torch.rand(6, 11, 24, 24)
        base = torch.rand(6, 3, 72, 72)
        target = base.clone()
        target[:2] += .05
        joint_error(net, features, base, target).mean().backward()
        for expert in net.experts.values():
            self.assertGreater(expert.body[-2].weight.grad.abs().sum().item(), 0)

    def test_only_experts_and_router_changed(self):
        path = Path(__file__).resolve().parents[2] / 'models'
        net, _ = yukle(path/'detay6.pt', 'cpu')
        prev, _ = yukle(path/'detay5.pt', 'cpu')
        self.assertIs(type(net), Detail5)
        weights = net.state_dict()
        changed = {k for k, v in prev.state_dict().items() if not torch.equal(weights[k], v)}
        prefixes = ['router.'] + [f'experts.{name}.' for name in net.domains]
        self.assertTrue(all(k.startswith(tuple(prefixes)) for k in changed))
        for prefix in prefixes:
            self.assertTrue(any(k.startswith(prefix) for k in changed))
        with torch.no_grad():
            flat = torch.full((1, 3, 36, 36), .5)
            flow = torch.zeros(1, 2, 36, 36)
            state = None
            for _ in range(5):
                y, state = net.adim(flat, flow, state)
            self.assertLess((y[..., 48:60, 48:60]*255).std((2, 3)).max().item(), .1)
