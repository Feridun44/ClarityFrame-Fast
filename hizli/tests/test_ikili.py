import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hizli.ikili_klip import uret


class IkiliTest(unittest.TestCase):
    def test_real_pairs_stay_aligned(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            # Hedef 60, girdi 30 kare/sn: her girdi karesi hedefin iki katı sıradaki karesidir.
            for ad, boy, hiz in (("hr", "1080x1920", 60), ("lr", "480x854", 30)):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                f"testsrc2=size=1080x1920:rate={hiz}:duration=3", "-vf",
                                f"scale={boy.replace('x', ':')}:flags=area", "-c:v", "libx264", "-preset",
                                "ultrafast", "-crf", "12", str(t / f"{ad}.mp4")], check=True)
            v = dict(ad="y01", grup="egitim", hr=str(t / "hr.mp4"), lr=[str(t / "lr.mp4")])
            uret(v, t / "cikti", adet=2)
            klipler = sorted((t / "cikti/egitim").iterdir())
            self.assertEqual([k.name for k in klipler], ["y01_000", "y01_001", "y01_100", "y01_101"])
            for k in klipler:
                lr, hr = (np.load(k / f"{a}.npy") for a in ("lr", "hr"))
                self.assertEqual((lr.shape, hr.shape), ((32, 128, 128, 3), (32, 384, 384, 3)))
                kucuk = np.stack([cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA) for x in hr]).astype(int)
                fark = np.abs(kucuk - lr).mean()
                self.assertLess(fark, 12)
                if json.loads((k / "ayar.json").read_text())["sinif"] == "gercek":
                    self.assertLess(fark, np.abs(kucuk[1:] - lr[:-1]).mean())
            uret(v, t / "cikti", adet=2)  # Var olanlar yeniden üretilmez.


if __name__ == "__main__":
    unittest.main()
