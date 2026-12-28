import contextlib
import http.client
import json
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
import server
from test_engine import fake_model


class ApiTest(unittest.TestCase):
    def request(self, route, body=None, status=200):
        client, worker = socket.socketpair()
        with client, worker:
            client.settimeout(20)
            def serve():
                server.Handler(worker, ('local', 1), None)
                with contextlib.suppress(OSError):
                    worker.shutdown(socket.SHUT_WR)
            thread = threading.Thread(target=serve)
            thread.start()
            conn = http.client.HTTPConnection(server.host)
            conn.sock = client
            conn.request('POST' if body is not None else 'GET',
                         '/' + server.TOKEN + '/' + route, body,
                         {'Origin': 'http://' + server.host})
            response = conn.getresponse()
            data = response.read()
            thread.join()
            self.assertEqual(response.status, status)
            return data

    def test_missing_asset(self):
        with tempfile.TemporaryDirectory() as folder:
            server.host = '127.0.0.1:3333'
            root, server.ROOT = server.ROOT, Path(folder)
            try:
                self.assertEqual(self.request('', status=400), b'false')
            finally:
                server.ROOT = root

    def test_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            server.host = '127.0.0.1:3333'
            server.source = Path(folder) / 'input'
            server.target = Path(folder) / 'output.mp4'
            clip = Path(folder) / 'test.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=160x120:rate=10', '-t', '1', str(clip)], check=True)
            self.assertIn(b'ClarityFrame', self.request(''))
            self.assertEqual(json.loads(self.request('upload', clip.read_bytes()))['height'], 120)
            self.request('upload', b'broken', 400)
            self.assertTrue(self.request('frame?t=0.2&s=60&x=1').startswith(b'\xff\xd8'))
            self.request('export?s=60&x=1', b'')
            self.assertEqual(self.request('progress'), b'100')
            self.assertIn(b'ftyp', self.request('result')[:16])

    def test_fast_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            server.host = '127.0.0.1:3333'
            server.source = Path(folder) / 'input'
            server.target = Path(folder) / 'output.mp4'
            clip = Path(folder) / 'test.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'testsrc2=size=640x360:rate=10', '-t', '1', str(clip)], check=True)
            with fake_model(folder):
                self.assertEqual(json.loads(self.request('upload', clip.read_bytes()))['fast'], [1920, 1080])
                self.assertTrue(self.request('frame?t=0.2&m=fast').startswith(b'\xff\xd8'))
                self.request('export?m=fast', b'')
                self.assertEqual(server.engine.probe(server.target)['width'], 1920)
                for route, body in (('frame?t=0.2&m=fast', None), ('export?m=fast', b'')):
                    name = 'fast_frame' if body is None else 'fast_export'
                    for query, sharp in (('', False), ('&k=1', True), ('&k=0', False), ('&k=2', 'detail'), ('&k=2&v=6', 'detail6'), ('&k=1&v=6', True), ('&k=2&v=7', 'detail7'), ('&k=1&v=7', True), ('&k=0&v=7', False), ('&k=2&v=8', 'detail8'), ('&k=2&v=8&uhd=1', 'detail8-4k'), ('&k=1&v=8&uhd=1', True), ('&k=0&v=8&uhd=1', False), ('&k=2&v=9&uhd=1', 'detail9'), ('&k=1&v=9', True), ('&k=0&v=9', False), ('&k=3', 'animation'), ('&k=3&uhd=1', 'animation-4k'), ('&k=3&v=2', 'animation2'), ('&k=3&v=2&uhd=1', 'animation2-4k'), ('&k=0&v=2',False), ('&k=1&v=2',True), ('&k=4', 'maximum'), ('&k=4&uhd=1', 'maximum-4k')):
                        with mock.patch.object(server.engine, name, side_effect=ValueError) as call:
                            self.request(route + query, body, 400)
                        self.assertEqual(call.call_args.args[-1], sharp)
                        with mock.patch.object(server.engine, name, side_effect=ValueError) as call:
                            self.request(route + query + '&coreml=0', body, 400)
                        disabled = body is not None and sharp in ('detail', 'detail6', 'detail7', 'detail8', 'detail8-4k')
                        self.assertEqual(call.call_args.kwargs, {'coreml': False} if disabled else {})
            with mock.patch.object(server.engine, 'FAST_MODEL', Path(folder) / 'missing.pt'):
                self.assertIsNone(json.loads(self.request('upload', clip.read_bytes()))['fast'])
                self.request('export?m=fast', b'', 400)

    def test_progress_restarts_while_waiting(self):
        server.host = '127.0.0.1:3333'
        server.progress = 100
        with tempfile.TemporaryDirectory() as folder:
            server.source, server.target = Path(folder) / 'none', Path(folder) / 'output.mp4'
            with server.LOCK:  # A preview is still running.
                waiting = threading.Thread(target=self.request, args=('export?s=0&x=1', b'', 400))
                waiting.start()
                time.sleep(0.3)
                self.assertEqual(self.request('progress'), b'0')
            waiting.join()
