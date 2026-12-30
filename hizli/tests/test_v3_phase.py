"""Phase diversity must describe the whole sample set, not single frames."""
import unittest
import numpy as np

from hizli.v3_phase import information

TEK = [(.4, 0)]*4
DORT = [(.4, 0), (-.4, 0), (0, .4), (0, -.4)]


def olc(shifts, weight=1., sigma=None, **kw):
    f = np.zeros((len(shifts), 4, 6, 2), 'f')
    f[:] = np.array(shifts, 'f').reshape(-1, 1, 1, 2)
    w = np.full((len(shifts), 4, 6), weight, 'f')
    return {k: float(v.mean()) for k, v in information(f, w, sigma, **kw).items()}


class PhaseTests(unittest.TestCase):
    def test_repeated_phase_is_not_diversity(self):
        a, b = olc(TEK), olc(DORT)
        self.assertLess(a['diversity'], .5*b['diversity'])
        # Repeats reduce noise, so this map falls less than diversity.
        self.assertLess(a['recoverable'], .7*b['recoverable'])

    def test_no_new_information(self):
        for shifts in ([(0, 0)]*4, [(1, 0), (-2, 3), (5, 5)]):
            r = olc(shifts)
            for key in ('diversity', 'axis_x', 'axis_y'):
                self.assertLess(r[key], .02, (shifts, key))
            # Repeats still average noise, which is not new detail.
            self.assertLess(r['recoverable'], .7*olc(DORT)['recoverable'])

    def test_whole_pixels_do_not_change_the_phase(self):
        a, b = olc(DORT), olc([(x+3, y-2) for x, y in DORT])
        self.assertAlmostEqual(a['diversity'], b['diversity'], places=4)

    def test_repeats_add_almost_nothing(self):
        self.assertLess(olc([(.4, 0)]*20)['diversity']-olc([(.4, 0)])['diversity'], .03)

    def test_axes_are_separate(self):
        r = olc([(1/3, 0), (2/3, 0)])
        self.assertGreater(r['axis_x'], .8)
        self.assertLess(r['axis_y'], .1)

    def test_full_grid_is_complete(self):
        grid = [(x/3, y/3) for x in range(3) for y in range(3) if x or y]
        # The pixel area hides part of the spectrum, so even a full grid stays below 1.
        self.assertGreater(olc(grid)['diversity'], .8)
        self.assertGreater(olc(grid)['diversity'], olc(DORT)['diversity'])

    def test_uncertain_motion_and_occlusion(self):
        clean, noisy = olc(DORT), olc(DORT, sigma=.25)
        self.assertAlmostEqual(clean['diversity'], noisy['diversity'], places=4)
        self.assertLess(noisy['recoverable'], .7*clean['recoverable'])
        hidden = olc(DORT, weight=0.)
        for value in hidden.values():
            self.assertAlmostEqual(value, 0, places=5)

    def test_reports_regions_separately(self):
        f = np.zeros((4, 8, 16, 2), 'f')
        f[:, :, :8] = np.array(TEK, 'f').reshape(4, 1, 1, 2)
        f[:, :, 8:] = np.array(DORT, 'f').reshape(4, 1, 1, 2)
        r = information(f, np.ones((4, 8, 16), 'f'))['diversity']
        self.assertEqual(r.shape, (8, 16))
        self.assertLess(r[:, :8].max(), r[:, 8:].min())

    def test_sampling_step_and_empty(self):
        f = np.random.default_rng(0).normal(0, .01, (4, 30, 41, 2)).astype('f')+np.array(DORT, 'f').reshape(4, 1, 1, 2)
        w = np.ones(f.shape[:3], 'f')
        a, b = information(f, w), information(f, w, step=4)
        self.assertEqual(a['recoverable'].shape, b['recoverable'].shape)
        self.assertLess(np.abs(a['recoverable']-b['recoverable']).mean(), .02)
        self.assertEqual(information(f[:0], w[:0])['diversity'].max(), 0)


class ScaleTests(unittest.TestCase):
    """The pixel grid has the symmetry of a square, so must the measure, at any scale."""
    SETS = ([(.4, 0)], [(.3, .1), (-.2, .45)], [(.25, .5), (.7, .1), (-.4, -.35)])

    def both(self, a, b, scale, swap=False):
        a, b = olc(a, scale=scale, sigma=.1), olc(b, scale=scale, sigma=.1)
        for key in a:
            other = {'axis_x': 'axis_y', 'axis_y': 'axis_x'}.get(key, key) if swap else key
            self.assertAlmostEqual(a[key], b[other], places=4, msg=(scale, key))

    def test_symmetries(self):
        for scale in (2, 3, 4):
            for s in self.SETS:
                self.both(s, [(y, x) for x, y in s], scale, True)
                self.both(s, [(-y, x) for x, y in s], scale, True)
                self.both(s, [(-x, -y) for x, y in s], scale)
                self.both(s, [(-x, y) for x, y in s], scale)
                self.both(s, [(x+2, y-1) for x, y in s], scale)

    def test_repeats_axes_and_lattice(self):
        for scale in (2, 3, 4):
            step = [i/scale for i in range(scale)]
            one, two = [(x, 0) for x in step[1:]], [(x, y) for x in step for y in step if x or y]
            self.assertLess(olc([(0, 0), (1, 2)], scale=scale)['diversity'], .01)
            self.assertLess(olc([(.4, 0)]*8, scale=scale)['diversity'], olc([(.4, 0)], scale=scale)['diversity']+.03)
            line, full = olc(one, scale=scale), olc(two, scale=scale)
            self.assertLess(line['axis_y'], .01)
            self.assertGreater(line['axis_x'], .9)
            self.assertGreater(full['diversity'], .7)
            self.assertGreater(full['diversity'], 1.5*line['diversity'])


class PlanesTests(unittest.TestCase):
    def test_v2_reliability_sees_the_set(self):
        from unittest.mock import patch
        from hizli import v2
        rng = np.random.default_rng(1)
        y = v2.blur(rng.uniform(0, 255, (48, 48)).astype('f'), 1)
        refs = [(i, y+i) for i in (1, 2, 3)]

        def run(shifts, **kw):
            flows = iter(shifts)

            def fake(a, b, subpixel=True):
                f = np.zeros((*a.shape, 2), 'f')+np.array(next(flows), 'f')
                return f, -f, a.copy(), np.ones_like(a), np.zeros_like(a)
            with patch.object(v2, 'align', fake):
                info = v2.planes(y, refs, **kw)[0]
            return [float(info[k][12:-12, 12:-12].mean()) for k in ('diversity', 'reliability')]
        one, spread = [(.4, 0)]*3, [(.4, 0), (-.4, .4), (0, -.4)]
        self.assertAlmostEqual(run(one)[1], run(spread)[1], places=2)
        a, b = run(one, measure='information'), run(spread, measure='information')
        self.assertLess(a[0], .6*b[0])
        self.assertLess(a[1], .6*b[1])


if __name__ == '__main__':
    unittest.main()
