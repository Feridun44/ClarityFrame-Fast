import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import engine
from hizli.yuz import YuzDetay, uygula


class YuzTest(unittest.TestCase):
    def setUp(self):
        self.k = np.full((200, 240, 3), (110, 130, 150), np.uint8)
        self.y = np.array([60, 65, 105, 105, 90, 100, 135, 100, 114, 125, 100, 139, 125, 140, .98])
        cv2.ellipse(self.k, (90, 100), (10, 4), 0, 0, 360, (20, 40, 60), -1)
        self.k = cv2.GaussianBlur(self.k, (7, 7), 1.4)

    def test_sinir_ve_renk(self):
        k = self.k.copy()
        a = uygula(k, [self.y])
        np.testing.assert_array_equal(k, self.k)
        degisim = a.astype(int) - k
        self.assertGreater(np.abs(degisim).max(), 0)
        self.assertLessEqual(np.abs(degisim).max(), 5)
        np.testing.assert_array_equal(degisim[..., 0], degisim[..., 2])
        np.testing.assert_array_equal(a[:, :30], k[:, :30])
        np.testing.assert_array_equal(uygula(k, [self.y, self.y]), a)

    def test_belirsiz_ve_net(self):
        zayif = self.y.copy()
        zayif[14] = .82
        kucuk = self.y.copy()
        kucuk[2] = 12
        for aday in (None, [], [zayif], [kucuk]):
            np.testing.assert_array_equal(uygula(self.k, aday), self.k)
        net = np.random.default_rng(3).integers(0, 256, self.k.shape, dtype=np.uint8)
        np.testing.assert_array_equal(uygula(net, [self.y]), net)

    def test_bozuk_model(self):
        with tempfile.NamedTemporaryFile() as f, self.assertRaises(ValueError):
            YuzDetay(f.name)

    def test_sunucu(self):
        with patch.object(engine, 'FAST_FACE_MODEL', '/tmp/model.onnx'), \
                patch.object(engine, 'fast_size', return_value=True), \
                patch.object(engine, 'probe', return_value={}), patch.object(engine, 'run') as run:
            for preview in (False, True):
                engine.fast_export('in.mp4', 'out.mp4', None, preview=preview)
                args = run.call_args.args[0]
                self.assertEqual(args[args.index('--yuz-modeli')+1], '/tmp/model.onnx')
