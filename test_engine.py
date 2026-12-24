import tempfile
import unittest
import subprocess
from pathlib import Path
import engine


class Tests(unittest.TestCase):
    def test_video(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'örnek video.mp4'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=12', '-f', 'lavfi', '-i',
                            'sine=frequency=440', '-t', '1', str(clip)], check=True)
            self.assertEqual(engine.probe(clip)['width'], 320)
            self.assertNotEqual(engine.frame(clip, 0, 0), engine.frame(clip, 0, 70))
            out = clip.with_name('result.mp4')
            progress = []
            engine.export(clip, out, 50, 2, progress.append)
            self.assertEqual(engine.probe(out)['width'], 640)
            self.assertTrue(progress)
            self.assertIn(b'audio', subprocess.check_output(
                ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', str(out)]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            engine.filters(101, 1)
        with self.assertRaises(ValueError):
            engine.filters(50, 8)
        with self.assertRaises(ValueError):
            engine.probe(Path('missing.mp4'))
