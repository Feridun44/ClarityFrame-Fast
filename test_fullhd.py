import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import engine
import server
import test_http


class AutoHD(unittest.TestCase):
    def test_fullhd_keeps_legacy_export_options(self):
        with mock.patch.object(engine, 'run') as run:
            engine.export('input', 'out', 0, 1, None)
            self.assertNotIn('-fps_mode', run.call_args.args[0])
            engine.export('input', 'out', 0, 1, None, custom='null')
            self.assertIn('passthrough', run.call_args.args[0])
        self.assertEqual(engine.resized(360, 640, 1080), (1080, 1920))

    def test_sizes(self):
        for w, h, size, fit in [
                (256,144,[1920,1080],[1920,1080]), (480,854,[1080,1920],[1080,1920]),
                (1280,720,[1920,1080],[1920,1080]), (640,480,[1920,1080],[1440,1080]),
                (720,720,[1920,1080],[1080,1080]), (720,1280,[1080,1920],[1080,1920])]:
            result = engine.full_hd(dict(width=w,height=h))
            self.assertEqual((result['size'],result['fit']), (size,fit))
        self.assertEqual(engine.full_hd(dict(width=720,height=576,pixelAspect=64/45))['fit'],[1920,1080])
        for w,h in [(1920,1080),(3840,2160),(1080,1920),(2560,900)]:
            self.assertIsNone(engine.full_hd(dict(width=w,height=h)))

    def test_workflow(self):
        api = test_http.ApiTest()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(engine, 'FAST_PLATFORM', False):
            root = Path(tmp)
            server.host = '127.0.0.1:3333'
            server.source, server.target = root/'input', root/'output.mp4'
            src = root/'source.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=320x240:rate=8',
                            '-t','0.5',str(src)],check=True)
            for i in range(2):
                if i:
                    subprocess.run(['ffmpeg','-v','error','-display_rotation','90','-i',str(src),
                                    '-c','copy',str(root/'rot.mp4')],check=True)
                    src = root/'rot.mp4'
                plan=json.loads(api.request('upload',src.read_bytes()))['fullHD']
                self.assertFalse(server.target.exists())
                self.assertEqual(plan['size'], [1080,1920] if i else [1920,1080])
                for before in (0,1):
                    self.assertTrue(api.request(f'frame?m=fullhd&original={before}&t=0').startswith(b'\xff\xd8'))
                result=json.loads(api.request('export?m=fullhd',b''))
                self.assertEqual(result['method'],'ffmpeg')
                self.assertEqual(result['size'],plan['size'])
                self.assertEqual(api.request('progress'),b'100')
                self.assertIn(b'ftyp',api.request('result')[:16])

    def test_failed_model_falls_back_and_preserves_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp)/'input.mp4', Path(tmp)/'out.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=256x144:rate=10',
                            '-t','0.5',str(src)],check=True)
            with mock.patch.object(engine,'fast_size',return_value=(1920,1080)), \
                 mock.patch.object(engine,'neural_ready',return_value=True), \
                 mock.patch.object(engine,'fast_export',side_effect=ValueError) as failed:
                result=engine.auto_export(src,out,lambda _:None)
                failed.assert_called_once()
                self.assertEqual(result['method'],'ffmpeg')
                self.assertEqual(engine.probe(out)['width'],1920)
                data=out.read_bytes()
                with self.assertRaises(FileExistsError):
                    engine.auto_export(src,out,lambda _:None)
                self.assertEqual(data,out.read_bytes())

    def test_mps_diagnostics(self):
        self.addCleanup(engine.neural_error.cache_clear)
        for code, stderr, expected in [(-6,b'Xbyak','Xbyak'),(2,b'','Metal'),(3,b'','convolution'),(0,b'',None)]:
            engine.neural_error.cache_clear()
            with mock.patch.object(subprocess,'run',return_value=mock.Mock(returncode=code,stderr=stderr)):
                error = engine.neural_error('python')
                if expected:
                    self.assertIn(expected,error)
                else:
                    self.assertIsNone(error)

    def test_require_ai_never_substitutes_scaling(self):
        self.addCleanup(engine.neural_error.cache_clear)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(engine,'probe',return_value={}), \
             mock.patch.object(engine,'full_hd') as plan, mock.patch.object(engine,'export') as fallback, \
             mock.patch.object(engine,'fast_export',side_effect=ValueError('failed')):
            out = Path(tmp)/'out.mp4'
            for ready in (True,False):
                plan.return_value = dict(neural=ready)
                with mock.patch.object(subprocess,'run',return_value=mock.Mock(returncode=2,stderr=b'')):
                    with self.assertRaisesRegex(ValueError,'failed' if ready else 'Metal'):
                        engine.auto_export('input',out,lambda _:None,require_ai=True)
                self.assertFalse(out.exists())
                fallback.assert_not_called()
