import unittest
import numpy as np
from hizli.v5e import prepare, stabilize

class Stabilization(unittest.TestCase):
    def test_cut_and_steady(self):
        grid=np.indices((60,36),dtype='f')[::-1].transpose(1,2,0)
        x=np.full((180,108),80,np.uint8)
        y=x+95
        for n in ([],[prepare(x,x)],[prepare(y,y)]):
            np.testing.assert_array_equal(stabilize(prepare(x,x),n,grid),x)

    def test_wrong_source(self):
        x=np.full((180,108),80,np.uint8)
        with self.assertRaises(ValueError):
            prepare(x,x+70)
