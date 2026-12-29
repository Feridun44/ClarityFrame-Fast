import unittest
import numpy as np
from hizli.v2_guard import alpha, guarded_mask, protect, matched
from hizli.v2_guard_data import SOURCES, RESERVED


class GuardTests(unittest.TestCase):
    def test_sources(self):
        self.assertEqual(len(set(SOURCES)),22)
        self.assertFalse(set(SOURCES)&set(RESERVED))

    def test_bits(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0,256,(2,48,48,3),dtype=np.uint8)
        p = np.zeros((2,16,16),'f')
        p[:,4:,:] = 1
        m = alpha(p,(48,48))
        out = protect(a,255-a,m)
        self.assertTrue(np.array_equal(out[m==0],a[m==0]))
        self.assertTrue((m>0).any())

    def test_reject_false_positive(self):
        a = np.full((2,128,128,3),60,'uint8')
        p = np.ones((2,128,128),'f')
        grid = np.zeros((2,7,7),'i')
        self.assertFalse(guarded_mask(a,a,a+20,p,grid).any())

    def test_global_protection(self):
        a = np.full((1,128,128,3),70,'uint8')
        p = np.ones((1,128,128),'f')
        p[:,40:70,40:70] = 0
        gate = guarded_mask(a,a,a+10,p,np.ones((1,7,7),'i'))
        self.assertFalse(gate[:,40:70,40:70].any())
        self.assertTrue(gate[:,0,0].all())

    def test_invalid(self):
        x = np.zeros((1,6,6),'uint8')
        with self.assertRaises(ValueError):
            protect(x,x,x+np.nan)
        self.assertTrue(np.array_equal(matched(x,x),x))
