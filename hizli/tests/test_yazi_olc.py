import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from hizli import yazi_olc


class YaziOlcTest(unittest.TestCase):
    def test_perfect_output_beats_bicubic(self):
        rng = np.random.default_rng(0)
        zemin = np.full((32, 96, 96, 3), 120, np.uint8)
        hr = zemin.copy()
        hr[:, 24:72, 24:72] = rng.integers(0, 256, (48, 48, 1), np.uint8)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "k/v01_000").mkdir(parents=True)
            (t / "y/v01_900").mkdir(parents=True)
            np.save(t / "k/v01_000/hr.npy", zemin)
            np.save(t / "y/v01_900/hr.npy", hr)
            np.save(t / "y/v01_900/lr.npy", hr[:, 1::3, 1::3])
            np.save(t / "y/v01_900/akis.npy", np.zeros((32, 32, 32, 2), "float16"))
            (t / "y/v01_900/ayar.json").write_text(json.dumps(dict(kaynak="v01_000")))
            with mock.patch.object(yazi_olc, "buyut", lambda yol, cihaz: lambda lr, akis: list(hr)):
                p = yazi_olc.olc([t / "y/v01_900"], t / "k", ["tam.pt"], "cpu")
        self.assertGreater(p["tam"]["iz"], .99)
        self.assertGreater(p["tam"]["iz"], p["bikubik"]["iz"])
        self.assertGreater(p["tam"]["ssim"], p["bikubik"]["ssim"])

    def test_models_with_the_same_name_are_refused(self):
        with mock.patch.object(yazi_olc, "buyut", lambda yol, cihaz: None):
            for modeller in (["a/net.pt", "b/net.pt"], ["a/bikubik.pt"]):
                with self.assertRaisesRegex(ValueError, "Aynı adlı"):
                    yazi_olc.olc([], Path("k"), modeller, "cpu")


if __name__ == "__main__":
    unittest.main()
