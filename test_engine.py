import contextlib
import tempfile
import unittest
import subprocess
from unittest import mock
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


FAKE = """#!/bin/sh
# Stands in for `python -m hizli.infer IN OUT --model M`: writes the 3x size and reports time.
echo sure=0.5
exec ffmpeg -nostdin -v error -i "$3" -vf scale=1920:1080 "$4"
"""


@contextlib.contextmanager
def fake_model(folder):
    python, model = Path(folder) / 'python', Path(folder) / 'model.pt'
    python.write_text(FAKE)
    python.chmod(0o755)
    model.touch()
    with mock.patch.multiple(engine, FAST_PYTHON=python, FAST_MODEL=model, FAST_PLATFORM=True):
        yield


def pixels(jpeg):
    return subprocess.run(['ffmpeg', '-v', 'error', '-f', 'mjpeg', '-i', '-', '-vf', 'scale=64:36',
        '-pix_fmt', 'gray', '-f', 'rawvideo', '-'], input=jpeg, capture_output=True).stdout


class FastTests(unittest.TestCase):
    def clip(self, folder, size='640x360', seconds='1'):
        clip = Path(folder) / 'clip.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc2=size={size}:rate=10',
                        '-t', seconds, str(clip)], check=True)
        return clip

    def test_size_only_for_small_sources(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            self.assertEqual(engine.fast_size(dict(width=640, height=360)), (1920, 1080))
            self.assertEqual(engine.fast_size(dict(width=360, height=640)), (1080, 1920))
            self.assertEqual(engine.fast_size(dict(width=480, height=854)), (1080, 1920))
            self.assertEqual(engine.fast_size(dict(width=1280, height=720)), (3840, 2160))
            self.assertEqual(engine.fast_size(dict(width=720, height=1280)), (2160, 3840))
            self.assertEqual(engine.fast_size(dict(width=960, height=540)), (2880, 1620))
            self.assertIsNone(engine.fast_size(dict(width=1920, height=1080)))
            with mock.patch.object(engine, 'FAST_MODEL', Path(folder) / 'missing.pt'):
                self.assertIsNone(engine.fast_size(dict(width=640, height=360)))

    def test_model_reads_up_to_720p_without_shrinking_it(self):
        for size, read in {(480, 854): (480, 854), (854, 480): (854, 480), (853, 479): (854, 480),
                           (640, 360): (640, 360), (256, 144): (640, 360), (1280, 720): (1280, 720),
                           (1920, 1080): (1280, 720)}.items():
            self.assertEqual(engine.model_input(*size), read, size)

    def test_export_reports_progress(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            out, progress = Path(folder) / 'out.mp4', []
            engine.fast_export(self.clip(folder), out, progress.append)
            self.assertEqual(engine.probe(out)['width'], 1920)
            self.assertEqual(progress, [0.5])

    def test_sharp_look_reaches_the_model(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            clip, seen = self.clip(folder), []
            real = engine.run
            with mock.patch.object(engine, 'run', lambda command, *a, **k: (seen.append(command), real(command, *a, **k))):
                engine.fast_export(clip, Path(folder) / 'a.mp4', lambda seconds: None)
                engine.fast_export(clip, Path(folder) / 'b.mp4', lambda seconds: None, True)
                engine.fast_frame(clip, 0.2, True)
            self.assertEqual([c[-2:] == ['--keskin', '0.4'] for c in seen], [False, True, True])
            self.assertNotIn('--keskin', seen[0])
            with mock.patch.object(engine, 'run') as run:
                engine.fast_export(clip, Path(folder) / 'd.mp4', lambda _: None, 'detail')
                args = run.call_args.args[0]
                self.assertIn('--detay', args)
                self.assertNotIn('--keskin', args)
                self.assertIn(str(engine.DETAIL_MODEL), args)
                self.assertNotIn('--cipsiz', args)
                engine.fast_export(clip, Path(folder) / 'd.mp4', lambda _: None, 'detail', coreml=False)
                self.assertEqual(run.call_args.args[0], args + ['--cipsiz'])
                engine.fast_export(clip, Path(folder) / 'd.mp4', lambda _: None, 'detail6')
                self.assertEqual(run.call_args.args[0], args[:-2] + [str(engine.DETAIL6_MODEL), '--detay'])
                engine.fast_export(clip, Path(folder) / 'd.mp4', lambda _: None, 'detail7')
                self.assertEqual(run.call_args.args[0], args[:-2] + [str(engine.DETAIL7_MODEL), '--detay'])
                for mode in ('detail8', 'detail8-4k'):
                    engine.fast_export(clip, Path(folder) / 'd.mp4', lambda _: None, mode)
                    expected = args[:-2] + [str(engine.DETAIL7_MODEL), '--detay', '--detay8', str(engine.DETAIL8_MODEL)]
                    self.assertEqual(run.call_args.args[0], expected + (['--uhd'] if mode.endswith('4k') else []))
                for baseline in seen:
                    self.assertIn(str(engine.FAST_MODEL), baseline)
                    self.assertNotIn('--detay', baseline)

    def test_large_source_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            clip = self.clip(folder, '1920x1080')
            with self.assertRaises(ValueError):
                engine.fast_export(clip, Path(folder) / 'out.mp4', print)
            with self.assertRaises(ValueError):
                engine.fast_frame(clip, 0.5)

    def test_failed_model_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            engine.FAST_PYTHON.write_text('#!/bin/sh\nexit 1\n')
            with self.assertRaises(ValueError):
                engine.fast_export(self.clip(folder), Path(folder) / 'out.mp4', print)

    def test_preview_shows_the_same_frame(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            clip = self.clip(folder, seconds='2')
            for second in (0, 0.24, 0.25, 1.3, 1.9):
                shown = pixels(engine.fast_frame(clip, second))
                gap = {t: sum(abs(a - b) for a, b in zip(shown, pixels(engine.frame(clip, t, 0))))
                       for t in (0, 0.2, 0.3, 0.4, 1.2, 1.3, 1.4, 1.8, 1.9)}
                self.assertEqual(min(gap, key=gap.get), {0.24: 0.3, 0.25: 0.3}.get(second, second))

    def test_preview_of_avi_without_frame_times(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            clip = self.clip(folder, seconds='2')
            frames = {i: pixels(engine.frame(clip, i / 10, 0)) for i in range(20)}
            for codec in ('libx264', 'mpeg4'):
                avi = Path(folder) / f'{codec}.avi'
                subprocess.run(['ffmpeg', '-v', 'error', '-i', str(clip), '-c:v', codec, '-bf', '2',
                                '-b:v', '20M', str(avi)], check=True)
                for second, index in ((0, 0), (0.24, 3), (1.2, 12), (1.9, 19), (5, 19)):
                    for show in (lambda: engine.frame(avi, second, 0), lambda: engine.fast_frame(avi, second)):
                        shown = pixels(show())
                        nearest = min(frames, key=lambda i: sum(abs(a - b) for a, b in zip(shown, frames[i])))
                        self.assertEqual(nearest, index, (codec, second))

    def test_preview_of_uneven_and_late_video(self):
        with tempfile.TemporaryDirectory() as folder, fake_model(folder):
            late, uneven = Path(folder) / 'late.mp4', Path(folder) / 'uneven.mp4'
            clip = self.clip(folder)
            subprocess.run(['ffmpeg', '-v', 'error', '-itsoffset', '2', '-i', str(clip), '-f', 'lavfi', '-i',
                            'sine', '-t', '3', '-c:v', 'copy', str(late)], check=True)
            # Frames 0-4 stay 0.1 s apart, later ones are 0.5 s apart.
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(clip), '-vf',
                            "setpts='if(lt(N,5),N*0.1,0.5+(N-5)*0.5)/TB'", '-fps_mode', 'vfr', str(uneven)], check=True)
            for path, second in ((late, 0), (late, 2.45), (uneven, 0.3), (uneven, 1.2), (uneven, 9)):
                shown, plain = (pixels(f) for f in (engine.fast_frame(path, second), engine.frame(path, second, 0)))
                self.assertLess(sum(abs(a - b) for a, b in zip(shown, plain)) / len(plain), 1.5, (path.name, second))

