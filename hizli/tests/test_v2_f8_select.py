import unittest
import numpy as np
from hizli.v2_f8_select import choose


class Selection(unittest.TestCase):
    def setUp(self):
        self.low = np.full((3,32,32,3),90,'uint8')
        self.old = np.full((3,96,96,3),95,'uint8')
        self.half = self.old-5
        self.mask = np.zeros(self.old.shape[:3],'f')

    def selected(self):
        return choose(self.low,self.mask,self.old,self.half)

    def test_absent_and_broad(self):
        self.assertIs(self.selected(),self.old)
        self.mask.fill(.6)
        self.assertIs(self.selected(),self.old)

    def test_spatial(self):
        self.mask[:,:12] = 1
        self.assertIs(self.selected(),self.old)
        self.mask[:,:12] = .5
        self.assertIs(self.selected(),self.half)

    def test_flicker(self):
        self.mask[:,:12] = .4
        self.half[1] += 3
        self.assertIs(self.selected(),self.old)
