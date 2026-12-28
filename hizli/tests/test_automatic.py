from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from engine import AUTO_MODEL
from hizli.anim2 import Deblur
from hizli.temporal_clean import clean, measure, fuse
from hizli.train_anim2 import augment, load
from hizli.maximum import finish


class TestAutomatic(unittest.TestCase):
    def test_motion_transform(self):
        x = torch.arange(6.).reshape(1, 6, 1, 1)
        for i in range(8):
            y = augment(x.clone(), i)
            velocity = [-3 if i & 1 else 3, -4 if i & 2 else 4]
            if i & 4:
                velocity.reverse()
            self.assertEqual(y.flatten().tolist(), [0, 1, 2, *velocity, 5])

    def test_separate_caches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, prefix in enumerate(('train', 'aug18', 'val')):
                np.save(root / (prefix+'-clip.npy'), np.array([index]))
            self.assertEqual(load(root, 'train').item(), 0)
            self.assertEqual(load(root, 'train', 18).item(), 1)
            self.assertEqual(load(root, 'val', 18).item(), 2)
            with self.assertRaises(ValueError):
                load(root, 'train', 8)

    def test_window(self):
        with patch('hizli.temporal_clean.fuse', side_effect=lambda a,b,n: (a,b)):
            result = list(clean(range(8), 0))
            self.assertEqual([i for i, _ in result], list(range(8)))
            self.assertEqual(result[3][1], [0,1,2,4,5,6])
            self.assertEqual(result[-1][1], [4,5,6])
            self.assertEqual(list(clean([], 0)), [])

    def test_flat_and_cut(self):
        a = np.full((75, 85, 3), 80, np.uint8)
        self.assertEqual(measure(a), 0)
        np.testing.assert_array_equal(a, fuse(a, [a, 255-a], 4))
        np.testing.assert_array_equal(a, finish(a, a))

    def test_noisy_static(self):
        rng = np.random.default_rng(731)
        frames = [rng.normal(125,3,(96,128,1)).astype(np.uint8).repeat(3,2) for _ in range(7)]
        noise = measure(frames[0])
        self.assertGreater(noise, 0)
        out = list(clean(frames, noise))
        self.assertLess(out[3].std(), frames[3].std())

    def test_model(self):
        state = torch.load(AUTO_MODEL, weights_only=True, map_location='cpu')
        Deblur().load_state_dict(state['model'])
        self.assertGreater(state['step'], 0)
