import unittest
import numpy as np
from hizli.detay import detay


class DetailTest(unittest.TestCase):
    def test_flat(self):
        src = np.full((16, 16, 3), 120, np.uint8)
        out = np.full((48, 48, 3), 128, np.uint8)
        np.testing.assert_array_equal(detay(src, out), out)

    def test_texture_bounded_and_non_mutating(self):
        src = np.full((16, 16, 3), 120, np.uint8)
        src[:, ::2] += 20
        out = np.full((48, 48, 3), 128, np.uint8)
        result = detay(src, out)
        self.assertTrue((out == 128).all())
        self.assertGreater(result.std(), 0)
        self.assertLessEqual(np.abs(result.astype(int) - 128).max(), 14)
        self.assertEqual(result.dtype, np.uint8)

    def test_detail_weights(self):
        from pathlib import Path
        import torch
        from hizli.model import AkisliAg
        folder = Path(__file__).resolve().parents[2] / 'models'
        base, detail = [torch.load(folder / name, map_location='cpu', weights_only=True)
                        for name in ('hizli.pt', 'detay3.pt')]
        self.assertGreater(detail['step'], 0)
        self.assertEqual(detail['version'], 3)
        prior = torch.load(folder / 'detay.pt', map_location='cpu', weights_only=True)
        changed = [name for name, tensor in detail['model'].items()
                   if not torch.equal(tensor, prior['model'][name])]
        self.assertTrue(changed)
        self.assertTrue(all(name.startswith('ince_govde.') for name in changed))
        net = AkisliAg(**detail['mimari'])
        net.load_state_dict(detail['model'])
        self.assertTrue(torch.equal(base['model']['govde.0.weight'], net.govde[0].weight))
        self.assertFalse(torch.equal(base['model']['ince_govde.3.weight'], net.son_katman.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))

    def test_fine_texture_loss(self):
        from hizli.train_detail import fibers, loss
        low, high = fibers(np.random.default_rng(1), 32)
        self.assertEqual(low.shape, (3, 32, 32))
        self.assertEqual(high.shape, (3, 96, 96))
        self.assertEqual(loss(high[None], high[None]).item(), 0)
        self.assertGreater(loss(high[None]*0, high[None]).item(), 0)

    def test_no_visible_grid_on_flat_fields(self):
        import torch
        from pathlib import Path
        from hizli.infer import yukle
        model = Path(__file__).resolve().parents[2] / 'models/detay3.pt'
        net, _ = yukle(model, 'cpu')
        flat = torch.linspace(.05, .95, 5)[:, None, None, None].expand(5, 3, 36, 36)
        state = None
        with torch.no_grad():
            for _ in range(5):
                out, state = net.adim(flat, torch.zeros(5, 2, 36, 36), state)
            sigma = (255 * out[:, :, 48:60, 48:60]).std((2, 3))
            self.assertLess(sigma.max().item(), .1)

    def test_portrait_crops(self):
        import torch
        from hizli.train_portrait import portrait
        rng = np.random.default_rng(99)
        im = np.zeros((576, 576, 3), np.uint8)
        im[:, :, 2] = 255
        for region in range(4):
            x, y = portrait(im, region, rng)
            self.assertEqual(x.shape, (3, 40, 40))
            self.assertEqual(y.shape, (3, 120, 120))
            self.assertTrue(torch.all(x[0] > .97))
            self.assertTrue(torch.all(y[0] == 1))
