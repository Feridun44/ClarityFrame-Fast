import unittest
import numpy as np
from hizli.v2_f8 import windows
from hizli.v2_f8_eval import compare


class Phase8Guard(unittest.TestCase):
    def test_boundaries(self):
        x = np.zeros((12,5,5,3),'uint8')
        x[:,0,0,0] = np.arange(12)
        for i,(q,c) in enumerate(windows(x)):
            self.assertEqual(q[c,0,0,2],i)
            self.assertLessEqual(len(q),7)
            self.assertEqual(c,min(3,i))

    def test_protect(self):
        a = np.full((2,32,32,3),88,'uint8')
        mask = np.zeros(a.shape[:3],'f')
        mask[:,:10] = 1
        mask[:,10:20] = .5
        out = compare(a,a+3,a+20,mask)['guard']
        for m,n in [(1,108),(.5,98),(0,88)]:
            self.assertTrue((out[mask==m]==n).all())

    def test_texture_guard(self):
        from hizli.v2_f8_blend import transfer
        a = np.full((2,32,32,3),100,'uint8')
        a[:,::2] = 160
        delta = np.full(a.shape[:3],-12,'f')
        delta[:,::2] = 12
        mask = np.ones_like(delta)
        mask[:,:,:16] = 0
        y = transfer(a,delta,mask)
        self.assertTrue(np.array_equal(y[:,:,:16],a[:,:,:16]))
        self.assertTrue(np.any(y[:,:,16:]!=a[:,:,16:]))
        self.assertTrue(np.array_equal(transfer(a,-delta,mask),a))
