import unittest

import torch
import torch.nn.functional as F

from hizli.geri_kazan import enerji, kayip
from hizli.train_akisli import piksel_kaybi


class GeriKazanTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.hr = torch.rand(1, 2, 3, 48, 48)
        self.bulanik = F.avg_pool2d(self.hr[0], 3, 1, 1)[None]

    def test_perfect_output_is_cheapest(self):
        self.assertLess(kayip(self.hr, self.hr), .002)
        self.assertLess(kayip(self.hr, self.hr), kayip(self.bulanik, self.hr))

    def test_blur_loses_energy(self):
        self.assertLess(enerji(self.bulanik).mean(), .6 * enerji(self.hr).mean())

    def test_energy_term_penalises_blur_beyond_pixels(self):
        fark = kayip(self.bulanik, self.hr) - piksel_kaybi(self.bulanik, self.hr)
        self.assertGreater(fark, .4 * (enerji(self.hr) - enerji(self.bulanik)).mean())

    def test_flat_image_has_finite_gradient(self):
        y = torch.zeros(1, 1, 3, 48, 48, requires_grad=True)
        kayip(y, torch.zeros_like(y)).backward()
        self.assertTrue(torch.isfinite(y.grad).all())


if __name__ == "__main__":
    unittest.main()
