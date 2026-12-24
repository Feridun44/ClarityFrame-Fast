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

    def test_rotation(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'phone.mp4'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=12', '-t', '0.5', '-c:v', 'libx264',
                            str(clip.with_name('flat.mp4'))], check=True)
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-display_rotation', '90', '-i',
                            str(clip.with_name('flat.mp4')), '-c', 'copy', str(clip)], check=True)
            info = engine.probe(clip)
            self.assertEqual((info['width'], info['height']), (180, 320))
            out = clip.with_name('result.mp4')
            engine.export(clip, out, 0, 1, lambda _: None)
            result = engine.probe(out)
            self.assertEqual((result['width'], result['height']), (180, 320))

    def test_audio_longer_than_video(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'tail.mp4'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=12:duration=1', '-f', 'lavfi', '-i',
                            'sine=frequency=440:duration=3', str(clip)], check=True)
            self.assertLess(engine.probe(clip)['duration'], 1.5)
            last = engine.frame(clip, 2.5, 0)
            self.assertTrue(last.startswith(b'\xff\xd8'))
            self.assertNotEqual(last, engine.frame(clip, 0, 0))

    def test_sparse_frames_and_late_video(self):
        with tempfile.TemporaryDirectory() as folder:
            sparse = Path(folder) / 'sparse.mkv'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=1:duration=3', '-f', 'lavfi', '-i',
                            'sine=duration=6', str(sparse)], check=True)
            self.assertTrue(engine.frame(sparse, 5.5, 0).startswith(b'\xff\xd8'))
            stream = Path(folder) / 'stream.ts'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=10:duration=1', '-f', 'lavfi', '-i',
                            'sine=duration=3', str(stream)], check=True)
            self.assertTrue(engine.frame(stream, 2.5, 0).startswith(b'\xff\xd8'))
            late = Path(folder) / 'late.mp4'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-itsoffset', '0.5', '-f', 'lavfi',
                            '-i', 'testsrc2=size=320x180:rate=10:duration=1', '-f', 'lavfi',
                            '-i', 'sine=duration=1', '-c:v', 'libx264', str(late)], check=True)
            self.assertAlmostEqual(engine.probe(late)['duration'], 1.5, delta=0.1)
            self.assertNotEqual(engine.frame(late, 1.4, 0), engine.frame(late, 0.9, 0))
            tilted = Path(folder) / 'tilted.mp4'
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-display_rotation', '45', '-i',
                            str(late), '-c', 'copy', str(tilted)], check=True)
            info = engine.probe(tilted)
            self.assertEqual((info['width'], info['height']), (320, 180))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            engine.filters(101, 1)
        with self.assertRaises(ValueError):
            engine.filters(50, 8)
        with self.assertRaises(ValueError):
            engine.probe(Path('missing.mp4'))
        with self.assertRaises(ValueError):
            engine.frame(Path('missing.mp4'), float('nan'), 0)
