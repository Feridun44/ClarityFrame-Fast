from pathlib import Path
import unittest
import numpy as np
import torch
from hizli.detail8 import Detail8, align, render


class TestDetail8(unittest.TestCase):
    def test_cut_and_missing_neighbor(self):
        black = np.zeros((48, 48, 3), np.uint8)
        y = np.zeros((144, 144), np.uint8)
        self.assertFalse(align(black, y, black+255, y+255).any())
        self.assertFalse(align(black, y, None, None).any())

    def test_flat_edges_and_count(self):
        net = Detail8()
        net.load_state_dict(torch.load(Path(__file__).resolve().parents[2]/'models/detay8.pt',
                                       weights_only=True, map_location='cpu'))
        for scale in (False, True):
            def pairs():
                for value in (0, 125, 255):
                    yield (np.full((48,48,3), value, np.uint8),
                           np.full((144,144,3), value, np.uint8))
            self.assertEqual(list(render(net, [], 'cpu', scale)), [])
            result = list(render(net, pairs(), 'cpu', scale))
            self.assertEqual(len(result), 3)
            size = 288 if scale else 144
            for frame, value in zip(result, (0, 125, 255)):
                self.assertEqual(frame.shape, (size,size,3))
                self.assertTrue((frame == value).all())

    def test_stroke_recovery_is_bounded(self):
        from hizli.detail8 import protect_texture
        image = torch.zeros(1, 1, 24, 24)
        image[..., 11:13] = 1.
        faded = image*.7
        corrected = protect_texture(image, faded)
        self.assertGreater(corrected[..., 12].mean().item(), .7)
        self.assertLessEqual((corrected-faded).abs().max().item(), .03001)
        self.assertTrue(torch.equal(corrected[..., :4], image[..., :4]))
