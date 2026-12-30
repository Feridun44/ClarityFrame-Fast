import unittest
import numpy as np

from hizli import v3_align, v3_trust
from hizli.tests.test_v3_align import scene


class TrustTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.true, self.r = scene()
        self.f, self.back = v3_align.flow(self.a, self.b)[0], v3_align.flow(self.b, self.a)[0]

    def test_ordered_probabilities(self):
        p = v3_trust.probabilities(self.a, self.b, self.f, self.back)
        self.assertEqual(p.shape, (128, 128, 3))
        self.assertTrue(((p >= 0) & (p <= 1)).all() and (np.diff(p, axis=2) >= 0).all())
        self.assertGreater(p[self.r < 18, 1].mean(), .8)

    def test_consistent_but_wrong_flow_is_not_trusted(self):
        # Both directions agree, so the forward backward check alone sees nothing.
        f, r = self.f+np.array([.8, 0], 'f'), self.back-np.array([.8, 0], 'f')
        inner = np.s_[16:-16, 16:-16]
        old = v3_align._judge(self.a, self.b, f, r)[3][inner].mean()
        self.assertLess(v3_trust.probabilities(self.a, self.b, f, r)[inner][..., 1].mean(), .3)
        # The whole pair may be turned down, which is even safer than a low weight.
        judged = v3_align._judge(self.a, self.b, f, r, True)
        self.assertLess(0 if judged is None else judged[3][inner].mean(), min(old, .3))

    def test_flat_area_and_spread(self):
        flat = np.full((64, 64), 90, 'f')
        zero = np.zeros((64, 64, 2), 'f')
        p = v3_trust.probabilities(flat, flat, zero, zero)
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(v3_trust.spread(np.array([1, 1, 1.])), v3_trust.spread(np.array([0, .5, .7])))


if __name__ == '__main__':
    unittest.main()
