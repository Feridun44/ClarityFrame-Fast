import unittest
import numpy as np
from hizli.v5j import correct,prepare,warp,grid

class Trajectory(unittest.TestCase):
    def test_identity(self):
        x=np.arange(540*960,dtype='uint8').reshape(960,540)
        np.testing.assert_array_equal(warp(x,np.zeros_like(grid),.32),x)
    def test_cut(self):
        a=np.full((1920,1080),60,np.uint8)
        item=prepare(a,b'')
        other=prepare(a+110,b'')
        self.assertIs(correct(item,[other,other],True)[0],a)
    def test_boundary(self):
        a=np.full((1920,1080),60,np.uint8)
        self.assertIs(correct(prepare(a,b''),[],False)[0],a)
    def test_safe_intervals(self):
        from hizli.v5j import envelope
        self.assertEqual([envelope(i) for i in (174,219,310)], [0,0,1])
