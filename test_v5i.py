import unittest
import numpy as np
from hizli.v5i import prepare,restore
class TestV5I(unittest.TestCase):
    def test_cut(self):
        a=np.full((1920,1080),70,np.uint8)
        np.testing.assert_array_equal(restore(prepare(a),[prepare(a+100)]),a)
    def test_constant(self):
        a=np.full((1920,1080),105,np.uint8)
        np.testing.assert_array_equal(restore(prepare(a),[prepare(a)]*2),a)
    def test_single(self):
        a=np.full((1920,1080),105,np.uint8)
        np.testing.assert_array_equal(restore(prepare(a),[]),a)
