import json
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import engine

ROOT = Path(__file__).resolve().parent / 'dist'
TOKEN = secrets.token_urlsafe(32)
LOCK = threading.Lock()
TICKET = threading.Lock()
progress = 0
latest = 0


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime='application/json', status=200):
        file = isinstance(data, Path)
        if not file and not isinstance(data, bytes):
            data = json.dumps(data).encode()
        # Measure before sending the status line, so a missing file can still get a clean 400.
        size = data.stat().st_size if file else len(data)
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        if mime == 'video/mp4':
            self.send_header('Content-Disposition', 'attachment; filename="ClarityFrame.mp4"')
        self.end_headers()
        if file:
            with data.open('rb') as source:
                shutil.copyfileobj(source, self.wfile)
        else:
            self.wfile.write(data)

    def do_GET(self):
        global progress
        url = urlsplit(self.path)
        if self.headers.get('Host') != host or not url.path.startswith('/' + TOKEN + '/'):
            return self.send_error(404)
        route = url.path.split('/', 2)[2]
        params = parse_qs(url.query)
        sharp = params.get('k') == ['1']
        if params.get('k') == ['4']:
            sharp = 'maximum-4k' if params.get('uhd') == ['1'] else 'maximum'
        if params.get('k') == ['3']:
            sharp = 'animation2' if params.get('v') == ['2'] else 'animation'
            if params.get('uhd') == ['1']:
                sharp += '-4k'
        if params.get('k') == ['2']:
            sharp = {'6': 'detail6', '7': 'detail7', '8': 'detail8', '9': 'detail9'}.get(params.get('v', [''])[0], 'detail')
            if sharp == 'detail8' and params.get('uhd') == ['1']:
                sharp = 'detail8-4k'
        try:
            if self.command == 'GET':
                if route in ('', 'app.js', 'app.css'):
                    return self.reply(ROOT / (route or 'index.html'),
                                      {'': 'text/html; charset=utf-8', 'app.js': 'text/javascript',
                                       'app.css': 'text/css'}[route])
                if route == 'progress':
                    return self.reply(progress)
                if route == 'result':
                    return self.reply(target, 'video/mp4')
                if route == 'frame' and params.get('m') == ['fullhd']:
                    with LOCK:
                        data = engine.auto_frame(source, float(params['t'][0]), params.get('original') == ['1'])
                    return self.reply(data, 'image/jpeg')
                if route == 'frame' and params.get('m') == ['fast']:
                    return self.reply(self.fast_frame(float(params['t'][0]), sharp), 'image/jpeg')
                if route == 'frame':
                    with LOCK:
                        data = engine.frame(source, float(params['t'][0]),
                                            int(params['s'][0]), int(params['x'][0]))
                    return self.reply(data, 'image/jpeg')
            elif self.headers.get('Origin') == 'http://' + host:
                if route == 'export':
                    progress = 0  # The old 100% must not show while this waits for a preview.
                with LOCK:
                    if route == 'upload':
                        return self.upload()
                    if route == 'export':
                        return self.encode(params, sharp)
            self.send_error(404)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError):
            self.reply(False, status=400)

    do_POST = do_GET

    def fast_frame(self, second, sharp):
        global latest
        with TICKET:
            latest += 1
            mine = latest
        with LOCK:
            # Each preview takes seconds, so skip the ones the user already moved past.
            if mine != latest:
                raise ValueError()
            return engine.fast_frame(source, second, sharp)

    def upload(self):
        remaining = int(self.headers['Content-Length'] or 0)
        if remaining <= 0 or remaining > shutil.disk_usage(source.parent).free:
            raise ValueError()
        incoming = source.with_suffix('.part')
        try:
            with incoming.open('wb') as output:
                while remaining:
                    block = self.rfile.read(min(remaining, 1024*1024))
                    if not block:
                        raise ValueError()
                    output.write(block)
                    remaining -= len(block)
            info = engine.probe(incoming)
            incoming.replace(source)
            target.unlink(missing_ok=True)
            self.reply(info | dict(fullHD=engine.full_hd(info), fast=engine.fast_size(info), detail=engine.DETAIL_MODEL.is_file(),
                                   detail6=engine.DETAIL6_MODEL.is_file(),
                                   detail7=engine.DETAIL7_MODEL.is_file(),
                                   sizes8=[engine.resized(info['width'], info['height'], n) for n in (1080, 2160)],
                                   animation=engine.animation_available(),
                                   automatic=engine.animation_available() and engine.AUTO_MODEL.is_file(),
                                   animation2=engine.animation_available() and engine.ANIM2_MODEL.is_file(),
                                   detail9=engine.detail9_available(),
                                   detail8=engine.DETAIL7_MODEL.is_file() and engine.DETAIL8_MODEL.is_file()))
        finally:
            incoming.unlink(missing_ok=True)

    def encode(self, params, sharp):
        global progress
        progress = 0
        duration = engine.probe(source)['duration']

        def update(seconds):
            global progress
            progress = min(99, int(100 * seconds / duration))

        result = True
        temp = target.with_name('processing.mp4')
        temp.unlink(missing_ok=True)
        if params.get('m') == ['fullhd']:
            result = engine.auto_export(source, temp, update, require_ai=params.get('require_ai') == ['1'])
        elif params.get('m') == ['fast']:
            if sharp in ('detail', 'detail6', 'detail7', 'detail8', 'detail8-4k') and params.get('coreml') == ['0']:
                engine.fast_export(source, temp, update, sharp, coreml=False)
            else:
                selections = engine.fast_export(source, temp, update, sharp)
                if sharp in engine.MAXIMUM:
                    result = dict(scenes=selections)
        else:
            engine.export(source, temp, int(params['s'][0]), int(params['x'][0]), update)
        temp.replace(target)
        progress = 100
        self.reply(result)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        source = Path(directory) / 'input'
        target = Path(directory) / 'output.mp4'
        host = f'127.0.0.1:{server.server_port}'
        address = f'http://{host}/{TOKEN}/'
        print(address, flush=True)
        if '--headless' not in sys.argv:
            webbrowser.open(address)
        if '--desktop' in sys.argv:
            def watch():
                sys.stdin.read()
                server.shutdown()
            threading.Thread(target=watch, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
