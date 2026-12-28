import unittest
import numpy as np
import torch
from hizli.direct import Direct, blur
from hizli.direct_render import reconstruct


class DirectTests(unittest.TestCase):
    def test_center(self):
        model = Direct()
        x = torch.rand(1,5,20,21)
        y = torch.nn.functional.interpolate(x[:,:1],scale_factor=2,mode='bilinear',align_corners=False)
        torch.testing.assert_close(model(x)[:,:,2:-2,2:-2],y[:,:,2:-2,2:-2])

    def test_stream(self):
        model = Direct()
        frames = [np.full((34,38,3),v,np.uint8) for v in (39,210)]
        result = list(reconstruct(frames,model))
        self.assertEqual(len(result),2)
        for src,out in zip(frames,result):
            self.assertEqual(out.shape,(136,152,3))
            self.assertTrue(np.all(out==src[0,0]))

    def test_targets(self):
        x = torch.randn(2,20,48,48)
        for axis in (0,1):
            z = blur(x,axis)
            for i in (3,12,18):
                torch.testing.assert_close(x[:,i:i+2],z[:,i:i+2])
            torch.testing.assert_close(x[:,5:9],z[:,5:9])
            torch.testing.assert_close(x[:,14:],z[:,14:])
