import unittest
import numpy as np
from hizli.v5h import repair

class LocalRepair(unittest.TestCase):
    def test_outside(self):
        for i in (174,304,313,320):
            x=np.zeros((180,108),np.uint8)
            self.assertIs(repair(i,{i:x}),x)
    def test_flat(self):
        a=np.full((180,108),120,np.uint8)
        np.testing.assert_array_equal(a,repair(310,{i:a for i in range(308,313)}))
    def test_occlusion(self):
        a=np.full((180,108),120,np.uint8)
        b=a.copy()
        b[80:100,40:60]=220
        self.assertEqual(repair(310,{i:b if i==310 else a for i in range(308,313)})[90,50],220)
