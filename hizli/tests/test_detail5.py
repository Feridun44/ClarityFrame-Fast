from pathlib import Path
import unittest
import torch
from hizli.detail5 import Detail5
from hizli.infer import yukle
from hizli.train_experts import losses


class Detail5Test(unittest.TestCase):
    def test_separate_gradient_paths(self):
        net = Detail5(kanal=8, blok=1, ince=4, width=8, depth=1, expert_width=8)
        f = torch.rand(6,11,24,24)
        y = torch.rand(6,3,72,72)
        self.assertTrue(torch.equal(net.mix(f, y), y))
        target = y.clone()
        target[2:4] += .05
        losses(net, f, y, target, torch.ones(3)).backward()
        for name, expert in net.experts.items():
            self.assertEqual(bool(expert.body[-2].weight.grad.abs().sum()), name == 'scene')

    def test_weights_and_flat_field(self):
        path = Path(__file__).resolve().parents[2] / 'models'
        net,_ = yukle(path/'detay5.pt','cpu')
        base,_ = yukle(path/'detay4.pt','cpu')
        self.assertIsInstance(net, Detail5)
        weights = net.state_dict()
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(weights[name],value), name)
        for expert in net.experts.values():
            self.assertGreater(expert.body[-2].weight.abs().sum().item(),0)
        with torch.no_grad():
            flow = torch.zeros(1,2,36,36)
            flat = torch.full((1,3,36,36),.5)
            state = None
            for _ in range(5):
                y,state = net.adim(flat, flow, state)
            self.assertLess((y[...,48:60,48:60]*255).std((2,3)).max().item(), .1)
            x = torch.rand_like(flat)
            out,s = net.adim(x,flow,state)
            ref,t = base.adim(x,flow,state)
            self.assertTrue(torch.equal(s,t))
            self.assertTrue(torch.isfinite(out).all())
            self.assertLessEqual((out-ref).abs().max().item(),.0451)
            probs = net.logits(torch.cat((x,s),1)).softmax(1)
            self.assertTrue(torch.allclose(probs.sum(1),torch.ones_like(probs[:,0])))
