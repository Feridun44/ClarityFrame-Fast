import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from hizli.animation import restore


class AnimationTests(unittest.TestCase):
    def test_cut_and_static(self):
        a = np.full((64, 80, 3), 215, np.uint8)
        b = 255-a
        self.assertEqual(list(restore([])), [])
        for seq in ([a], [a, b, a], [a, a, a]):
            np.testing.assert_array_equal(list(restore(seq)), seq)

    def test_horizontal_blur(self):
        image = np.full((64, 96, 3), 48, np.uint8)
        image[:, 42:70] = 180
        image = cv.GaussianBlur(image, (11, 1), 2)
        seq = [np.roll(image, dx, 1) for dx in (-8, 0, 8)]
        def displacement(a, b):
            d = np.zeros((*a.shape[:2], 2), np.float32)
            d[..., 0] = np.argmax(b[0,:,0]) - int(np.argmax(a[0,:,0]))
            return d
        with patch('hizli.animation.akis_bul', displacement):
            out = list(restore(seq))[1]
        self.assertGreater(int(out[32,44,0])-int(out[32,39,0]),
                           int(image[32,44,0])-int(image[32,39,0]))
        self.assertLessEqual(cv.absdiff(image, out).max(), 9)

    def test_reject_inconsistent_flow(self):
        a = np.random.default_rng(0).integers(0, 255, (80, 96, 3), dtype=np.uint8)
        bad = np.full((80, 96, 2), 8, np.float32)
        with patch('hizli.animation.akis_bul', return_value=bad):
            np.testing.assert_array_equal(list(restore([a, a])), [a, a])


class ExportTests(unittest.TestCase):
    def test_colour_tags(self):
        """Players may show different colours when the tags are missing."""
        from hizli import animation, detail9
        def plain(stream, w, h):
            for raw in iter(lambda: stream.read(w*h*3), b''):
                image = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                yield image, image
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'in.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=10',
                            '-t', '0.4', '-pix_fmt', 'yuv420p', str(source)], check=True)
            animation.export(source, Path(folder) / 'animation.mp4', 1080,
                             renderer=lambda images: (i.repeat(4, 0).repeat(4, 1) for i in images))
            with patch.object(detail9, 'pairs', plain):
                detail9.export(source, Path(folder) / 'detail9.mp4')
            for name in ('animation', 'detail9'):
                with self.subTest(name):
                    tags = json.loads(subprocess.check_output([
                        'ffprobe', '-v', 'error', '-select_streams', 'V', '-show_entries',
                        'stream=color_range,color_space,color_transfer,color_primaries', '-of', 'json',
                        str(Path(folder) / f'{name}.mp4')]))['streams'][0]
                    self.assertEqual(tags, dict(color_range='tv', color_space='bt709',
                                                color_transfer='bt709', color_primaries='bt709'))
