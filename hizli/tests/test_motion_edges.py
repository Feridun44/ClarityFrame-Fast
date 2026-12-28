import unittest
import cv2 as cv
import numpy as np
import torch

from hizli.maximum import directional, scenes, finish
from hizli.train_motion_edges import edge_error


class MotionEdges(unittest.TestCase):
    def test_dim_cut_matching_histogram(self):
        a = np.zeros((120, 160, 3), np.uint8)
        a[:, :80] = 25
        b = a[:, ::-1].copy()
        seq = [a]*8 + [b]*8
        result = list(scenes(iter(seq)))
        self.assertEqual([k for k, _ in result], [0]*8 + [1]*8)
        self.assertTrue(all(item is frame for (_, item), frame in zip(result, seq)))

    def test_no_cut_for_gradual_change(self):
        seq = [np.full((96,128,3), i, np.uint8) for i in range(0,90,4)]
        self.assertEqual([k for k, _ in scenes(seq)], [0]*len(seq))

    def test_velocity_and_trust(self):
        y = np.full((64,96), 45, np.float32)
        y[:,48:] = 190
        blurred = cv.blur(y, (9,1))
        grid = np.stack(np.indices(y.shape,dtype=np.float32)[::-1],axis=-1)
        flow = np.zeros_like(grid)
        flow[...,0] = 16
        trust = np.ones_like(y)
        ink = np.zeros_like(y)
        delta = directional(blurred, flow, grid, trust, ink)
        self.assertLessEqual(np.abs(delta).max(), 10)
        self.assertLess(np.mean((blurred+delta-y)**2), np.mean((blurred-y)**2))
        for f,t in [(flow*2,trust), (flow,0*trust), (flow*0,trust), (flow[...,::-1].copy(),trust)]:
            np.testing.assert_allclose(directional(blurred, f, grid, t, ink), 0, atol=1e-4)

    def test_stationary_and_fast_edges(self):
        y = torch.zeros(1,1,48,48)
        shifted = y.clone()
        shifted[...,24:] = 1
        self.assertEqual(edge_error(y,y,y).item(),0)
        self.assertGreater(edge_error(shifted,y,y+1),edge_error(shifted,y,y))

    def test_no_flat_area_shift(self):
        for v in (0, 35, 255):
            a = np.full((77,115,3),v,np.uint8)
            np.testing.assert_array_equal(finish(a,a), a)
