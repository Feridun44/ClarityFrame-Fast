import unittest

import torch
import torch.nn.functional as F

from hizli.model import HizliAg


class ModelTest(unittest.TestCase):
    def test_shapes(self):
        net = HizliAg()
        with torch.inference_mode():
            self.assertEqual(net(torch.rand(1, 3, 64, 64)).shape, (1, 3, 192, 192))
            self.assertEqual(net(torch.rand(1, 3, 360, 640)).shape, (1, 3, 1080, 1920))

    def test_starts_as_bicubic(self):
        x = torch.rand(2, 3, 32, 48)
        base = F.interpolate(x, scale_factor=3, mode="bicubic", align_corners=False)
        self.assertLess((HizliAg()(x) - base).abs().max().item(), 1e-6)

    def test_is_small(self):
        self.assertLess(sum(p.numel() for p in HizliAg().parameters()), 100_000)


if __name__ == "__main__":
    unittest.main()
