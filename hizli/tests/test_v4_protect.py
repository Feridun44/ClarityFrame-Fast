import unittest
import numpy as np
from hizli.v4_protect import background, blend, certain, strength
from hizli.tests.test_v4_carry import scene

SHAPE = (240, 192)
FACE = [[.4, .2, .2, .2, 1.]]
TEXT = [[.2, .8, .6, .05, 1.]]


def person(on=True):
    m = np.zeros((60, 48), np.float32)
    if on:
        m[10:40, 18:30] = 1
    return m


class ProtectTests(unittest.TestCase):
    def test_people_and_text_are_closed_and_background_is_open(self):
        allowed = background([person()] * 9, [FACE] * 9, [TEXT] * 9, SHAPE)[4]
        self.assertEqual(allowed[40:160, 72:120].max(), 0)
        self.assertEqual(allowed[int(.8 * 240):int(.85 * 240), 40:150].max(), 0)
        self.assertGreater(allowed[5:20, 5:20].min(), .9)

    def test_lost_person_closes_the_whole_frame_and_returns_slowly(self):
        people = [person(i != 10) for i in range(21)]
        faces = [FACE if i != 10 else [] for i in range(21)]
        allowed = background(people, faces, [[]] * 21, SHAPE)
        self.assertEqual(allowed[10].max(), 0)
        self.assertLess(allowed[11].max(), allowed[14].max())
        self.assertGreater(allowed[20].max(), .9)

    def test_blurred_face_is_uncertain_even_when_a_body_is_found(self):
        self.assertEqual(list(certain([person()] * 3, [FACE, [], FACE])), [True, False, True])

    def test_shot_without_people_is_open(self):
        self.assertTrue(certain([person(False)] * 3, [[]] * 3).all())
        self.assertEqual(background([person(False)], [[]], [[]], SHAPE)[0].min(), 1)

    def test_text_missed_in_one_frame_stays_closed(self):
        texts = [TEXT, TEXT, [], TEXT, TEXT]
        allowed = background([person(False)] * 5, [[]] * 5, texts, SHAPE)[2]
        self.assertEqual(allowed[int(.8 * 240):int(.85 * 240), 40:150].max(), 0)

    def test_closed_area_is_bit_exact(self):
        base, made = scene(0), scene(0, 1)
        allowed = np.ones(SHAPE, np.float32)
        allowed[:, :96] = 0
        out = blend(base, made, allowed)
        self.assertTrue(np.array_equal(out[:, :96], base[:, :96]))
        self.assertGreater(np.abs(out[:, 110:].astype(int) - base[:, 110:]).mean(), 1)
        self.assertTrue(np.array_equal(blend(base, made, allowed * 0), base))

    def test_bad_sizes_and_edges(self):
        with self.assertRaises(ValueError):
            blend(scene(0), scene(0)[:100], np.ones(SHAPE))
        edge = [[-.1, .9, .3, .2, 1.]]
        self.assertEqual(background([person(False)], [edge], [[]], (191, 427))[0].shape, (191, 427))
        self.assertEqual(list(strength([True])), [1])


if __name__ == "__main__":
    unittest.main()
