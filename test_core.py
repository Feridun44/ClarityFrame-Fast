import json
import subprocess
import tempfile
import unittest
from pathlib import Path

CORE = str(Path(__file__).resolve().parent / 'core.sh')


def streams(path):
    info = json.loads(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,start_time',
         '-of', 'json', str(path)]))
    return {s['codec_type']: float(s['start_time']) for s in info['streams']}


class CoreTests(unittest.TestCase):
    def test_failure_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'in.mp4'
            out = Path(folder) / 'out.mp4'
            bad = Path(folder) / 'bad.bin'
            bad.write_bytes(b'0' * 10)
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=848x480:rate=10:duration=0.5', str(clip)], check=True)
            run = subprocess.run(['bash', CORE, str(clip), str(out), '82', '0', '0', 'reference'],
                                 env={'PATH': '/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin',
                                      'CF_MODEL': str(bad)}, capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertFalse(out.exists())
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()),
                             ['bad.bin', 'in.mp4'])

    def test_reference_needs_a_model(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'in.mp4'
            out = Path(folder) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=848x480:rate=10:duration=0.3', str(clip)], check=True)
            for extra in ({}, {'CF_MODEL': str(Path(folder) / 'missing.bin')}):
                run = subprocess.run(['bash', CORE, str(clip), str(out), '82', '0', '0', 'reference'],
                                     env={'PATH': '/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin',
                                          **extra}, capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn('CF_MODEL', run.stderr)
                self.assertFalse(out.exists())

    def test_existing_target_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'in.mp4'
            out = Path(folder) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=10:duration=0.3', str(clip)], check=True)
            out.write_bytes(b'mine')
            self.assertNotEqual(subprocess.run(['bash', CORE, str(clip), str(out), '50'],
                                               capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), b'mine')

    def test_keeps_audio_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / 'late.mp4'
            out = Path(folder) / 'out.mp4'
            subprocess.run(['ffmpeg', '-v', 'error',
                            '-itsoffset', '0.5', '-f', 'lavfi', '-i',
                            'testsrc2=size=320x180:rate=10:duration=1',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.5',
                            '-c:v', 'libx264', '-c:a', 'aac', str(clip)], check=True)
            source = streams(clip)
            self.assertGreater(source['video'] - source['audio'], 0.4)
            subprocess.run(['bash', CORE, str(clip), str(out), '50'], check=True)
            result = streams(out)
            self.assertAlmostEqual(result['video'] - result['audio'],
                                   source['video'] - source['audio'], delta=0.05)


if __name__ == '__main__':
    unittest.main()
