import unittest
import numpy as np
from hizli.phase_guard import phase_guard


class PhaseGuardTest(unittest.TestCase):
    def setUp(self):
        gray = np.where(np.indices((160,256))[1] % 32 < 16, 80, 176)
        self.x = np.repeat(gray[...,None], 3, axis=2).astype('uint8')

    def score(self, other):
        return phase_guard(other, self.x)[24:-24,24:-24].mean()

    def test_match(self):
        self.assertGreater(self.score(self.x), .99)
        self.assertGreater(self.score(self.x+15), .99)
        self.assertGreater(self.score(np.roll(self.x, 1, axis=1)), .9)

    def test_conflict(self):
        self.assertLess(self.score(255-self.x), .05)
        self.assertLess(self.score(np.roll(self.x, 8, axis=1)), .3)

    def test_neutral(self):
        self.assertEqual(self.score(np.zeros_like(self.x)), 1)
        with self.assertRaises(ValueError):
            phase_guard(self.x, self.x[1:])
