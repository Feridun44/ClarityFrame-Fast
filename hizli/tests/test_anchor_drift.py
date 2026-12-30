import unittest
import numpy as np
from hizli.anchor_drift import drift
from hizli.structure_pass import combine


class DriftTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((128, 128), 'uint8')
        self.y = self.x.copy()
        self.y[72:120:4, 72:120] = 200
        self.pos = np.indices(self.x.shape, dtype='f')[::-1].transpose(1,2,0)
        self.ok = np.ones_like(self.x, dtype=bool)

    def test_detects_new_texture(self):
        result = drift(self.x, self.y, self.x, self.x, self.pos, self.ok)
        self.assertGreater(result['peak'], 1)
        self.assertEqual(result['xy'], [64,64])

    def test_true_change(self):
        result = drift(self.x, self.y, self.x, self.y, self.pos, self.ok)
        self.assertEqual(result['peak'], 0)

    def test_occluded(self):
        self.assertIsNone(drift(self.x,self.y,self.x,self.x,self.pos,~self.ok))

    def test_no_brightness_shift(self):
        g = np.full((120,110,3), (80,70,100), 'uint8')
        np.testing.assert_array_equal(combine(g, g+45), g)
        np.testing.assert_array_equal(combine(g, g+45, protect_edges=True), g)
        with self.assertRaises(ValueError):
            combine(g,g[:-1])

    def test_opposed_edge(self):
        guide = np.full((96, 96, 3), 95, 'uint8')
        guide[:, 48:] = 155
        other = np.full_like(guide, 125)
        plain = combine(guide, other)
        safe = combine(guide, other, protect_edges=True)
        def contrast(x):
            return int(x[48,48,0]) - int(x[48,47,0])
        self.assertGreater(contrast(safe), contrast(plain))
        np.testing.assert_array_equal(safe[:, :24], guide[:, :24])
