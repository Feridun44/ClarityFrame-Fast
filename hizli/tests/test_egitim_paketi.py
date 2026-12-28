import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from hizli.egitim_paketi import dusur, hazirla


class PaketTest(unittest.TestCase):
    def setUp(self):
        self.hr = np.random.default_rng(8).integers(0, 256, (12, 288, 288, 3), dtype=np.uint8)

    def test_gecersiz(self):
        with self.assertRaises(ValueError):
            dusur(self.hr, 5, 42)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p / 'kaynaklar.json').write_text('[{"id":"../abc"}]')
            with self.assertRaises(ValueError):
                hazirla(p, p/'out')

    def test_boyut(self):
        for profil in range(3):
            lr = dusur(self.hr, profil, 15)
            self.assertEqual(lr.shape, (12, 96, 96, 3))
            np.testing.assert_array_equal(lr, dusur(self.hr, profil, 15))

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg gerekli')
    def test_hazirla(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p/'klipler').mkdir()
            f = p/'klipler/42.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                            '-s', '288x288', '-i', '-', '-c:v', 'libx264rgb', '-crf', '0',
                            '-threads', '1', str(f)], input=self.hr.tobytes(), check=True)
            k = dict(id='42', profil=4, rgb_sha256=hashlib.sha256(self.hr.tobytes()).hexdigest(),
                     mp4_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            (p/'kaynaklar.json').write_text(json.dumps([k]))
            for _ in range(2):
                self.assertEqual(hazirla(p, p/'out'), 1)
            target = p/'out/commons42_00'
            np.testing.assert_array_equal(np.load(target/'hr.npy'), self.hr)
            self.assertEqual(np.load(target/'lr.npy').shape, (12, 96, 96, 3))
            f.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                hazirla(p, p/'out')
