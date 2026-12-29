import unittest
from pathlib import Path
import numpy as np
import torch
from hizli import motor,infer
from hizli.tests.test_motor import Sahte,kareler

class DetailMotorTests(unittest.TestCase):
    def test_extra_layers_run_even_after_fallback(self):
        for version in (4,5,6,7):
            net,tip=infer.yukle(Path(__file__).resolve().parents[2]/f'models/detay{version}.pt','cpu')
            frames=kareler(6)
            ref=np.stack([infer.buyut(net,tip,k,'cpu') for k in frames])
            for failure in (None,4):
                with self.subTest(version=version, failure=failure):
                    result=np.stack(list(motor.akit(net,tip,iter(frames),'cpu',None,Sahte(net,failure))))
                    self.assertEqual(result.shape,ref.shape)
                    self.assertLessEqual(np.abs(result.astype(int)-ref).max(),1)

    def test_only_explicit_models(self):
        from unittest.mock import patch
        from hizli.detail4 import Detail4
        from hizli.detail5 import Detail5
        from hizli.model import AkisliAg
        class Future(Detail5):
            pass
        with patch.object(motor, 'NeuralEngine') as chip:
            self.assertIsNone(motor.kur(Detail4(), 48, 64, 100, 'mps'))
            for cls in (AkisliAg, Detail5):
                self.assertIs(motor.kur(cls(), 48, 64, 100, 'mps'), chip.return_value)
            self.assertIsNone(motor.kur(Future(), 48, 64, 100, 'mps'))
