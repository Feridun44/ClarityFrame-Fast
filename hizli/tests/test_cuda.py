import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import engine
from hizli.infer import buyut, cihaz_tipi, yukle


class CihazTest(unittest.TestCase):
    def test_cpu(self):
        self.assertEqual(cihaz_tipi('cpu'), torch.float32)
        with self.assertRaises(ValueError):
            cihaz_tipi('cpu', True)

    @patch('torch.backends.mps.is_available', return_value=True)
    def test_mac(self, _):
        self.assertEqual(cihaz_tipi('mps'), torch.float16)

    @patch('torch.cuda.is_available', return_value=False)
    def test_gpu_yok(self, _):
        with self.assertRaisesRegex(RuntimeError, 'CUDA'):
            yukle('missing.pt', 'cuda')

    @patch('torch.cuda.is_available', return_value=True)
    @patch('torch.cuda.device_count', return_value=2)
    def test_secim(self, *_):
        self.assertEqual(cihaz_tipi('cuda'), torch.float32)
        self.assertEqual(cihaz_tipi('cuda:1', True), torch.float16)
        with self.assertRaises(ValueError):
            cihaz_tipi('cuda:2')

    def test_sunucu(self):
        info = dict(width=640, height=360)
        with patch.multiple(engine, FAST_PYTHON=Path(__file__), FAST_MODEL=Path(__file__),
                            FAST_DEVICE='cuda:1', FAST_PLATFORM=False, FAST_FP16=True), \
                patch.object(engine, 'cuda_available', return_value=False) as check, \
                patch.object(engine, 'probe', return_value=info), patch.object(engine, 'run') as run:
            self.assertIsNone(engine.fast_size(info))
            check.return_value = True
            for preview in (True, False):
                engine.fast_export('in.mp4', 'out.mp4', None, preview=preview)
                args = run.call_args.args[0]
                self.assertEqual(args[args.index('--cihaz')+1], 'cuda:1')
                self.assertIn('--fp16', args)
                self.assertEqual('--onizleme' in args, preview)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA donanımı gerekli')
    def test_cuda_model(self):
        model = Path(__file__).resolve().parents[2] / 'models/hizli.pt'
        rng = np.random.default_rng(44)
        a = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)

        def hesapla(fp16):
            net, tip = yukle(model, 'cuda', fp16)
            self.assertTrue(next(net.parameters()).is_cuda)
            return np.stack([buyut(net, tip, k, 'cuda', (1., .4))
                             for k in (a, np.roll(a, 1, axis=1), 255-a)])

        ref, aday = hesapla(False), hesapla(True)
        self.assertEqual(ref.shape, (3, 192, 288, 3))
        self.assertGreater(ref.std(), 1.)
        self.assertLess(np.abs(ref.astype(float)-aday).mean(), 1.)
