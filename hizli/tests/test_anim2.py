import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from hizli.anim2 import Deblur, features, restore
from hizli.train_anim2 import exposure, sample


class DeblurTest(unittest.TestCase):
    def test_scene_cut(self):
        a = np.zeros((57,71,3), np.uint8)
        x = features(255-a, a, None)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(np.count_nonzero(x[1:]), 0)

    def test_weights_and_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'net.pt'
            net = Deblur()
            torch.nn.init.constant_(net.out.bias, .4)
            torch.save({'model': net.state_dict()},p)
            a = np.full((37,65,3),70,np.uint8)
            b = 255-a
            for seq in ([],[a],[a,a],[a,b,a]):
                result = list(restore(seq,p,'cpu'))
                np.testing.assert_array_equal(result,seq)

    def test_simulated_streak(self):
        a = np.zeros((128,128),np.uint8)
        a[:,64:] = 255
        self.assertTrue(np.array_equal(a,exposure(a,0,12,.6)))
        blurred = exposure(a,12,0,.6)
        self.assertGreater(blurred[0,61],0)
        self.assertLess(blurred[0,65],255)
        b = sample([a,a,a],np.random.default_rng(9))
        self.assertEqual(b.shape,(6,80,80))
        self.assertTrue(np.isfinite(b).all())
        np.testing.assert_array_equal(b[5],(a[24:104,24:104].astype(np.float32)-128)/128)

    def test_checkpoint(self):
        root = Path(__file__).resolve().parents[2]
        state = torch.load(root/'models/animasyon2.pt',map_location='cpu',weights_only=True)
        net = Deblur()
        net.load_state_dict(state['model'])
        self.assertGreater(state['step'],0)
        with torch.no_grad():
            x = torch.randn(1,5,72,72)*.1
            output = net(x)
            self.assertTrue(torch.isfinite(output).all())
            self.assertGreater((output-x[:,:1]).abs().mean().item(),1e-6)
