import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch
import cv2

from engine import TEXTURE_MODEL
from hizli.texture import Refinement, Texture, load_texture, restore_texture
from hizli.train_texture import sources, metrics
from hizli.texture_gan import texture_error, critic, alignment_loss


class TextureTests(unittest.TestCase):
    def test_video_leakage(self):
        with TemporaryDirectory() as folder:
            for split in ('egitim','dogrulama'):
                path = Path(folder)/split/'v03_001'
                path.mkdir(parents=True)
                for name in ('hr.npy','lr.npy'):
                    (path/name).touch()
            with self.assertRaises(ValueError):
                sources([Path(folder)])

    def test_checkpoint_flat_and_cut(self):
        model = load_texture(TEXTURE_MODEL, 'cpu')
        low = [np.full((45,63,3),v,np.uint8) for v in (0, 140, 140, 255)]
        high = [cv2.resize(a,None,fx=4,fy=4) for a in low]
        out = list(restore_texture(low,high,model))
        np.testing.assert_array_equal(out,high)
        self.assertEqual(list(restore_texture([],[],model)),[])
        with self.assertRaises(ValueError):
            list(restore_texture(low,high[:-1],model))

    def test_temporal_error(self):
        batch = torch.zeros(1,20,48,48)
        net = Texture()
        self.assertEqual(metrics(net,batch).sum().item(),0)
        batch[:,9] = .1
        self.assertGreater(metrics(net,batch)[2].item(),0)
        batch[:,18:] = 1000
        self.assertEqual(metrics(net,batch)[2].item(),0)

    def test_missing_checkpoint_falls_back(self):
        from hizli.maximum import maximum
        with TemporaryDirectory() as root, patch('hizli.maximum.TEXTURE_MODEL',Path(root)/'missing.pt'), \
                patch('hizli.maximum.yukle',return_value=(None,None)), \
                patch('hizli.maximum.load_texture') as loader:
            self.assertEqual(list(maximum(iter([]), texture=True)),[])
            loader.assert_not_called()

    def test_experiment_is_opt_in(self):
        from hizli.maximum import maximum
        with patch('hizli.maximum.yukle',return_value=(None,None)), patch('hizli.maximum.load_texture') as load:
            self.assertEqual(list(maximum(iter([]))),[])
            load.assert_not_called()
            self.assertEqual(list(maximum(iter([]),texture=True)),[])
            load.assert_called_once()

    def test_training_gradient(self):
        model = Texture()
        values,pred,truth = metrics(model,torch.randn(2,20,48,48)*.05,images=True)
        cost = values.sum()+texture_error(pred,truth)-.001*critic()(pred).mean()
        cost.backward()
        self.assertTrue(torch.isfinite(cost))
        self.assertGreater(model.body[-2].weight.grad.abs().sum().item(),0)

    def test_extra_layers_and_checkpoint(self):
        model = Texture()
        with torch.no_grad(), TemporaryDirectory() as folder:
            model.body[-2].weight.fill_(.02)
            x = torch.rand(1,5,24,24)
            y = model(x)
            model.extra.append(Refinement())
            torch.testing.assert_close(model(x),y)
            model.extra[0].net[-1].bias.fill_(.1)
            path = Path(folder)/'extra.pt'
            torch.save({'model':model.state_dict(),'depth':1},path)
            restored = load_texture(path,'cpu')
            torch.testing.assert_close(restored(x),model(x))
            self.assertFalse(torch.equal(y,restored(x)))

    def test_alignment(self):
        x = torch.zeros(1,1,48,48)
        self.assertEqual(alignment_loss(x,x).item(),0)
        x[...,20:25] = 1
        self.assertLess(alignment_loss(x,x),alignment_loss(x.roll(4,3),x))
        noisy = (x*.5).requires_grad_()
        alignment_loss(noisy,x).backward()
        self.assertTrue(torch.isfinite(noisy.grad).all())

    def test_bounded(self):
        model = load_texture(TEXTURE_MODEL,'cpu')
        x = torch.rand(2,5,39,67)*2-1
        ref = torch.nn.functional.interpolate(x[:,:1],scale_factor=2,mode='bilinear',align_corners=False)
        with torch.no_grad():
            self.assertLessEqual((model(x)-ref).abs().max().item(),.32001)
