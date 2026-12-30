import unittest
from hizli.v4_guard import unstable

class GuardTests(unittest.TestCase):
    def test_growth(self):
        self.assertTrue(unstable([1.,1.1,1.36,1.7,1.75,2.13]))
        self.assertTrue(unstable([1.,1.35,1.31]))
        self.assertFalse(unstable([1.,1.35,.96]))
        self.assertFalse(unstable([1.]*6))
        for invalid in ([],[float('nan')]):
            with self.assertRaises(ValueError):
                unstable(invalid)
