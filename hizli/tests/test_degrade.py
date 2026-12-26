import json
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from hizli.degrade import ayar_sec, boz
from hizli.prepare_clips import hazirla, kirpim_sec


class Bozma(unittest.TestCase):
    def test_ayar(self):
        rng = np.random.default_rng(42)
        say = Counter()
        for _ in range(1000):
            a = ayar_sec(rng)
            sinif = a["sinif"]
            say[sinif] += 1
            if sinif == "temiz":
                self.assertIsNone(a["crf"])
                self.assertEqual(a["sigma"] + a["gurultu"], 0)
            else:
                lo, hi = (18, 27) if sinif == "hafif" else (28, 35)
                self.assertTrue(lo <= a["crf"] <= hi)
        for ad, n in zip(("temiz", "hafif", "agir"), (250, 550, 200)):
            self.assertAlmostEqual(say[ad], n, delta=50)

    def test_sira(self):
        for kesme in (False, True):
            renk = np.arange(32, dtype=np.uint8) * 7 + 18
            if kesme:
                renk = np.roll(renk, 16)
            boy = (192, 108) if kesme else (1080, 1920)
            kaynak = np.broadcast_to(renk[:, None, None, None], (32, *boy, 3))
            lr, a = boz(kaynak, np.random.default_rng(0))
            self.assertIsNotNone(a["crf"])
            self.assertEqual(lr.shape, (32, boy[0]//3, boy[1]//3, 3))
            self.assertEqual(lr.dtype, np.uint8)
            np.testing.assert_allclose(lr.mean((1, 2, 3)), renk, atol=4)
            tekrar, b = boz(kaynak, np.random.default_rng(0))
            self.assertEqual(a, b)
            np.testing.assert_array_equal(lr, tekrar)

    def test_kucultme_tirtik_uretmez(self):
        # Piksel piksel dama deseni küçülünce düz griye yakın olmalı.
        dama = (np.indices((96, 96)).sum(0) % 2 * 255).astype(np.uint8)
        kaynak = np.broadcast_to(dama[None, :, :, None], (2, 96, 96, 3))
        gorulen = set()
        for tohum in range(60):
            lr, a = boz(kaynak, np.random.default_rng(tohum))
            if a["sinif"] == "temiz":
                gorulen.add(a["filtre"])
                self.assertLess(lr[:, 4:-4, 4:-4].std(), 20, a["filtre"])
        self.assertEqual(len(gorulen), 3)

    def test_kirpim_siyah_banttan_kacar(self):
        rng = np.random.default_rng(1)
        kare = np.zeros((1080, 1920, 3), np.uint8)
        kare[140:940] = rng.integers(40, 220, (800, 1920, 3), dtype=np.uint8)
        for _ in range(20):
            y, x = kirpim_sec(kare, rng)
            self.assertGreaterEqual(3*y, 140 - 8)
            self.assertLessEqual(3*y + 384, 940 + 8)
        self.assertIsNone(kirpim_sec(np.full_like(kare, 120), rng))

    def test_webm(self):
        with tempfile.TemporaryDirectory() as tmp:
            ham = Path(tmp)
            out = ham / "klip"
            subprocess.run([
                "ffmpeg", "-v", "error", "-filter_threads", "1", "-f", "lavfi",
                "-i", "testsrc2=size=160x90:rate=24:duration=4",
                "-c:v", "libvpx-vp9", "-threads", "1", str(ham/"v01.webm")
            ], check=True)
            with patch("hizli.prepare_clips.LIMIT", 1), self.assertRaises(ValueError):
                hazirla(ham, out, ["v01"])
            self.assertFalse(out.exists())
            hazirla(ham, out, ["v01"], adet=2)
            konum = set()
            for i in range(2):
                p = out / "dogrulama" / f"v01_{i:03}"
                lr, hr = (np.load(p/f"{k}.npy") for k in ("lr", "hr"))
                self.assertEqual(lr.shape, (32, 128, 128, 3))
                self.assertEqual(hr.shape, (32, 384, 384, 3))
                self.assertEqual(lr.dtype, hr.dtype)
                self.assertEqual(hr.dtype, np.uint8)
                a = json.loads((p/"ayar.json").read_text())
                konum.add((a["x"], a["y"]))
                for j in (0, 15, 31):
                    ref = cv2.resize(hr[j], (128, 128), interpolation=cv2.INTER_AREA)
                    self.assertLess(cv2.absdiff(ref, lr[j]).mean(), 12)
            self.assertEqual(len(konum), 2)
            with patch("subprocess.run", side_effect=AssertionError):
                hazirla(ham, out, ["v01"], adet=2)
