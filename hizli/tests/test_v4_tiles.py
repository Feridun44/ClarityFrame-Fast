import unittest
import numpy as np
from hizli.v4_tiles import merge, split, starts


class TileTests(unittest.TestCase):
    def test_tiles_rebuild_the_image_for_awkward_sizes(self):
        for height, width in ((640, 360), (426, 192), (100, 90), (241, 240)):
            image = np.random.default_rng(0).integers(0, 256, (height, width, 3), np.uint8)
            tiles = split(image, 240, 40)
            np.testing.assert_array_equal(merge(tiles, height, width, 40, 8), image)

    def test_neighbours_share_the_requested_overlap(self):
        positions = starts(640, 240, 40)
        self.assertEqual((positions[0], positions[-1]), (0, 400))
        self.assertTrue(all(b - a <= 200 for a, b in zip(positions, positions[1:])))

    def test_brightness_difference_has_no_hard_seam(self):
        tiles = [(y, x, np.full_like(c, 100 + 20 * (x > 0))) for y, x, c in split(np.zeros((240, 360, 3), np.uint8), 240, 40)]
        joined = merge(tiles, 240, 360, 40, 8).astype(int)
        self.assertLessEqual(np.abs(np.diff(joined, axis=1)).max(), 2)

    def test_missing_tile_is_an_error(self):
        with self.assertRaises(ValueError):
            merge(split(np.zeros((640, 360, 3), np.uint8), 240, 40)[1:], 640, 360, 40, 8)


if __name__ == "__main__":
    unittest.main()
