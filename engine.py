import json
import math
import os
import subprocess
import sys
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

FF = ['ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
      '-format_whitelist', 'mov,matroska,webm,avi,mpegts,mpeg']

# The AI mode runs in its own Python because it needs PyTorch.
HERE = Path(__file__).resolve().parent
FAST_PYTHON = Path(os.environ.get('CF_FAST_PYTHON') or Path.home() / 'tools/clarity-env/bin/python')
FAST_MODEL = Path(os.environ.get('CF_FAST_MODEL') or HERE / 'models/hizli.pt').absolute()
DETAIL_MODEL = Path(os.environ.get('CF_DETAIL_MODEL') or HERE / 'models/detay5.pt').absolute()
FAST_PLATFORM = sys.platform == 'darwin'  # Runs on the Apple GPU.
DETAIL6_MODEL = HERE / 'models/detay6.pt'
DETAIL7_MODEL = HERE / 'models/detay7.pt'
DETAIL8_MODEL = HERE / 'models/detay8.pt'
FAST_CONTEXT = 9  # Earlier frames the preview feeds the model, which carries detail over time.


def probe(path):
    try:
        info = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
            '-format_whitelist', FF[-1], '-select_streams', 'V:0',
            '-show_entries', 'stream=width,height,duration,start_time,sample_aspect_ratio,avg_frame_rate,r_frame_rate,color_transfer'
            ':stream_side_data=rotation:stream_tags=rotate:format=duration,start_time',
            '-of', 'json', str(path)], stderr=subprocess.DEVNULL, timeout=30))
        stream, container = info['streams'][0], info['format']
        # Input seeking counts from the container start. A longer audio track
        # must not extend the timeline, but a late video start must.
        if 'duration' in stream:
            duration = (float(stream['duration']) + float(stream.get('start_time', 0))
                        - float(container.get('start_time', 0)))
        else:
            duration = float(container['duration'])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError()
        rotation = next((side['rotation'] for side in stream.get('side_data_list', [])
                         if 'rotation' in side), stream.get('tags', {}).get('rotate', 0))
        width, height = stream['width'], stream['height']
        sar = stream.get('sample_aspect_ratio', '1:1')
        ratio = Fraction(sar.replace(':', '/')) if sar not in ('N/A', '0:1', '0:0') else Fraction(1)
        if ratio <= 0 or min(width, height) <= 0:
            raise ValueError('Invalid dimensions')
        # FFmpeg applies quarter-turn display rotation on decode; other angles keep the canvas.
        if abs(round(float(rotation))) % 180 == 90:
            width, height = height, width
            ratio = 1 / ratio
        return dict(width=width, height=height, duration=duration, pixelAspect=float(ratio),
                    regular=stream.get('avg_frame_rate') == stream.get('r_frame_rate')
                    and stream.get('avg_frame_rate') not in (None, '0/0')
                    and abs(float(stream.get('start_time', 0))) < .001,
                    hdr=stream.get('color_transfer') in ('smpte2084', 'arib-std-b67'))
    except (KeyError, IndexError, ZeroDivisionError, subprocess.SubprocessError) as error:
        raise ValueError('Invalid video') from error


def filters(strength, scale):
    if not 0 <= strength <= 100 or scale not in (1, 2):
        raise ValueError()
    chain = []
    if strength:
        chain.append(f'hqdn3d={strength/30:.3f}:{strength/40:.3f}:0:0')
    chain.append(f'scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2:flags=lanczos')
    if strength:
        chain.append(f'unsharp=5:5:{strength/75:.3f}:5:5:0')
    return ','.join(chain)


def frame(path, second, strength, scale=1, *, custom=None):
    if not math.isfinite(second) or second < 0:
        raise ValueError()
    chain = (custom or filters(strength, scale)) + ",scale='min(iw,1600)':-2"

    def grab(before, after=0.0):
        return subprocess.run(FF + ['-ss', f'{before:.6f}', '-i', str(path), '-ss', f'{after:.6f}',
            '-map', '0:V:0', '-frames:v', '1', '-vf', chain, '-q:v', '2', '-c:v', 'mjpeg',
            '-f', 'image2pipe', '-'], capture_output=True, timeout=60)

    def plans():
        yield second, 0
        # Past the last video frame, show that frame instead.
        target = min(second, last_frame_time(path))
        yield target, 0
        # Sparse keyframes (one-GOP MPEG-TS) defeat input seeking; decode the rest.
        yield max(0, target - 10), min(10, target)
        yield 0, target

    if not has_times(path):
        times = frame_times(path)
        return still(['-i', str(path), '-map', '0:V:0'], f'select=eq(n\\,{frame_at(times, second)}),' + chain)
    for before, after in plans():
        result = grab(before, after)
        if not result.returncode and result.stdout:
            return result.stdout
        # Only "nothing decoded" moves on. Older FFmpeg exits 0 with no output,
        # newer reports that no packets arrived; other errors stay errors.
        if result.returncode and b'received no packets' not in result.stderr:
            raise subprocess.CalledProcessError(result.returncode, 'ffmpeg', stderr=result.stderr)
    raise ValueError('No video frame')


def still(source, chain):
    data = subprocess.run(FF + source + ['-vf', chain, '-fps_mode', 'passthrough', '-frames:v', '1',
        '-q:v', '2', '-c:v', 'mjpeg', '-f', 'image2pipe', '-'], capture_output=True, timeout=60, check=True).stdout
    if not data:
        raise ValueError('No video frame')
    return data


def has_times(path):
    """AVI files with B-frames store no display times, and seeking in them picks wrong frames."""
    packets = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
        '-protocol_whitelist', 'file', '-format_whitelist', FF[-1], '-select_streams', 'V:0',
        '-read_intervals', '%+#32', '-show_entries', 'packet=pts_time', '-of', 'json', str(path)],
        timeout=30)).get('packets', [])
    return all(p.get('pts_time') not in (None, 'N/A') for p in packets)


def frame_at(times, second):
    """Index of the first frame at or after `second`, or of the last one."""
    return next((i for i, time in enumerate(times) if time >= second - 1e-6), len(times) - 1)


def last_frame_time(path):
    """Seek position of the last video frame, read from packet headers without decoding."""
    start = float(json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
        '-protocol_whitelist', 'file', '-format_whitelist', FF[-1],
        '-show_entries', 'format=start_time', '-of', 'json', str(path)],
        timeout=30))['format'].get('start_time', 0))
    end, window = probe(path)['duration'], 2
    while True:
        packets = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
            '-protocol_whitelist', 'file', '-format_whitelist', FF[-1],
            '-select_streams', 'V:0', '-read_intervals', f'{max(0, end - window):.3f}%',
            '-show_entries', 'packet=pts_time', '-of', 'json', str(path)],
            timeout=60)).get('packets', [])
        times = [float(p['pts_time']) for p in packets if p.get('pts_time') not in (None, 'N/A')]
        if times or window >= end:
            break
        window *= 4
    if not times:
        raise ValueError('No video frame')
    # Seek 50 ms early: input seeking rebases timestamps, and landing just past the
    # last frame would drop it. At high frame rates this shows a frame a little earlier.
    return max(0, max(times) - start - 0.05)


def frame_times(path):
    """Seek position of every shown video frame, read without decoding."""
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
        '-protocol_whitelist', 'file', '-format_whitelist', FF[-1], '-select_streams', 'V:0',
        '-show_entries', 'packet=pts_time,flags:format=start_time:stream=avg_frame_rate', '-of', 'json', str(path)], timeout=60))
    start = float(info['format'].get('start_time', 0))
    if not has_times(path):
        # Such files have a constant frame rate, so the position in the file gives the time.
        rate = float(Fraction(info['streams'][0]['avg_frame_rate']))
        return [i / rate for i in range(len(info['packets']))]
    # Edit lists mark hidden frames with D.
    times = sorted(float(p['pts_time']) - start for p in info.get('packets', [])
                   if p.get('pts_time') not in (None, 'N/A') and 'D' not in p.get('flags', ''))
    if not times:
        raise ValueError('No video frame')
    return times


def resized(width, height, goal):
    """Even size with the given short side."""
    short = min(width, height)
    return tuple(goal if side == short else round(side * goal / short / 2) * 2 for side in (width, height))


def model_input(width, height):
    """Size the model reads. Shrinking 480p or 720p first measured worse than plain bicubic."""
    short = min(width, height)
    return resized(width, height, min(720, max(360, round(short / 2) * 2)))


def model_filter(width, height, w, h, color=''):
    """Önizleme ve dışa aktarmada modelin RGB okuma filtresi."""
    method = 'bicubic' if min(width, height) < 360 else 'area'
    return f'scale={w}:{h}:{color}flags={method}+accurate_rnd+full_chroma_int'


def model_output(width, height):
    """Size of the finished video: 1080p for sources up to 480p, three times the source above that."""
    size = resized(width, height, 360) if min(width, height) <= 480 else model_input(width, height)
    return tuple(side * 3 for side in size)


def fast_size(info):
    """Output size of the AI mode, or None when it cannot run or would lose detail."""
    if not (FAST_PLATFORM and FAST_PYTHON.is_file() and FAST_MODEL.is_file()):
        return None
    if min(info['width'], info['height']) > 720:
        return None
    return model_output(info['width'], info['height'])


def run(command, update, *, selections=None, **options):
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, **options) as process:
        for line in process.stdout:
            if selections is not None and line.startswith('scene='):
                selections.append(json.loads(line[6:]))
                continue
            seconds = update_time(line)
            if seconds is not None:
                update(seconds)
        if process.wait():
            raise ValueError('Encoding failed')


def update_time(line):
    key, _, value = line.strip().partition('=')
    if key == 'out_time_us' and value.isdigit():
        return int(value) / 1e6
    if key == 'sure':
        return float(value)
    return None


D9 = Path(os.environ.get('CF_REAL_ESRGAN') or Path.home() / 'tools/realesrgan').absolute()


TEXTURE_MODEL = HERE / 'models/texture.pt'
AUTO_MODEL = HERE / 'models/tek.pt'
ANIM2_MODEL = HERE / 'models/animasyon2.pt'
ANIMATIONS = ('animation', 'animation-4k', 'animation2', 'animation2-4k')


MAXIMUM = ('maximum', 'maximum-4k')


def animation_available():
    return os.access(D9 / 'realesrgan-ncnn-vulkan', os.X_OK) and all(
        (D9 / 'models' / ('realesr-animevideov3-x4.' + ext)).is_file() for ext in ('param', 'bin'))


def detail9_available():
    return os.access(D9 / 'realesrgan-ncnn-vulkan', os.X_OK) and all(
        (D9 / 'models' / ('realesrgan-x4plus.' + ext)).is_file() for ext in ('param', 'bin'))


def fast_export(path: Path, target: Path, update, sharp=False, *, coreml=True):
    if not fast_size(probe(path)):
        raise ValueError('AI mode unavailable')
    if sharp == 'faithful':
        return run([str(FAST_PYTHON), '-m', 'hizli.faithful', str(Path(path).absolute()),
                    str(Path(target).absolute()), '--height', '1080'], update, cwd=HERE)
    if sharp in MAXIMUM:
        if not animation_available() or not AUTO_MODEL.is_file():
            raise ValueError('Missing Maximum Quality runtime')
        selections = []
        run([str(FAST_PYTHON), '-m', 'hizli.maximum', str(Path(path).absolute()),
             str(Path(target).absolute()), '2160' if sharp.endswith('-4k') else '1080'],
            update, cwd=HERE, selections=selections)
        return selections
    if sharp in ANIMATIONS:
        if not animation_available():
            raise ValueError('Missing AnimeVideo v3 runtime')
        learned = sharp.startswith('animation2')
        if learned and not ANIM2_MODEL.is_file():
            raise ValueError('Missing animation deblur weights')
        return run([str(FAST_PYTHON), '-m', 'hizli.animation', str(Path(path).absolute()),
                    str(Path(target).absolute()), '2160' if sharp.endswith('-4k') else '1080']
                   + ([str(ANIM2_MODEL)] if learned else []),
                   update, cwd=HERE)
    if sharp == 'detail9':
        if not detail9_available():
            raise ValueError('Missing Detail 9 runtime')
        return run([str(FAST_PYTHON), '-m', 'hizli.detail9', str(Path(path).absolute()),
                    str(Path(target).absolute())], update, cwd=HERE)
    models = {'detail': DETAIL_MODEL, 'detail6': DETAIL6_MODEL, 'detail7': DETAIL7_MODEL,
              'detail8': DETAIL7_MODEL, 'detail8-4k': DETAIL7_MODEL}
    model = models.get(sharp, FAST_MODEL)
    flags = ['--keskin', '0.4'] if sharp else []
    if sharp in models:
        flags = ['--detay'] + ([] if coreml else ['--cipsiz'])
    if sharp in ('detail8', 'detail8-4k'):
        if not DETAIL8_MODEL.is_file():
            raise ValueError('Missing Detail 8 weights')
        flags.extend(['--detay8', str(DETAIL8_MODEL)])
        if sharp == 'detail8-4k':
            flags.append('--uhd')
    if not model.is_file():
        raise ValueError('Missing model')
    run([str(FAST_PYTHON), '-m', 'hizli.infer', str(Path(path).absolute()), str(Path(target).absolute()),
         '--model', str(model)] + flags, update, cwd=HERE)


def fast_frame(path, second, sharp=False):
    """The AI version of the frame that `frame` shows at the same time."""
    if not math.isfinite(second) or second < 0:
        raise ValueError()
    if not fast_size(probe(path)):
        raise ValueError('AI mode unavailable')
    times, timed = frame_times(path), has_times(path)
    if timed and second > times[-1]:
        second = last_frame_time(path)
    last = frame_at(times, second)
    first = max(0, last - FAST_CONTEXT)
    ahead = int(sharp in ('detail8', 'detail8-4k'))
    if sharp == 'detail9':
        first, ahead = max(0, last - 2), 2
    if sharp in ANIMATIONS:
        first, ahead = max(0, last - 1), 1
    if sharp in MAXIMUM or sharp == 'faithful':
        first, ahead = max(0, last - 4), 4
    seek = ['-ss', f'{max(0, times[first] - 0.001):.6f}'] if timed else []
    pick = '' if timed else f'select=gte(n\\,{first}),'
    with tempfile.TemporaryDirectory() as folder:
        part, big = Path(folder) / 'part.mkv', Path(folder) / 'big.mp4'
        # The model sees the frames one after another, so their real spacing does not matter here.
        subprocess.run(FF + seek + ['-i', str(path), '-map', '0:V:0',
            '-vf', pick + 'settb=1/30,setpts=N,fps=30', '-frames:v', str(last - first + 1 + ahead),
            '-c:v', 'libx264', '-qp', '0', '-preset', 'ultrafast', str(part)], check=True, timeout=60)
        fast_export(part, big, lambda seconds: None, sharp)
        if ahead:
            return still(['-i', str(big)], f"select=eq(n\\,{last-first}),scale='min(iw,1600)':-2")
        return still(['-i', str(big)], "reverse,scale='min(iw,1600)':-2")


def export(path: Path, target: Path, strength, scale, update, *, custom=None):
    command = FF + ['-i', str(path), '-map', '0:V:0', '-map', '0:a:0?',
        '-vf', custom or filters(strength, scale),
        *(['-fps_mode', 'passthrough'] if custom else []),
        '-c:v', 'libx264', '-preset', 'fast',
        '-crf', '14', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
        '-movflags', '+faststart', '-progress', 'pipe:1', '-n', str(target)]
    run(command, update)


_MPS_CHECK = """
import torch, cv2, sys
if not torch.backends.mps.is_available():
    sys.exit(2)
x = torch.ones((1, 1, 8, 8), device="mps")
y = torch.nn.functional.conv2d(x, x[:, :, :3, :3].contiguous())
sys.exit(0 if y.device.type == "mps" and (y.cpu() == 9).all().item() else 3)
"""


@lru_cache(maxsize=1)
def neural_error(python):
    """Isolate native aborts and force a synchronized Metal computation."""
    try:
        result = subprocess.run([str(python), '-c', _MPS_CHECK], cwd=HERE, timeout=25,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.TimeoutExpired:
        return 'PyTorch/MPS probe timed out'
    except (OSError, subprocess.SubprocessError):
        return 'Cannot start AI Python'
    if b'Xbyak' in result.stderr and result.returncode:
        return 'PyTorch Xbyak failure. Check the local Python runtime and Metal access.'
    return {0: None, 2: 'Metal unavailable', 3: 'Metal convolution failed'}.get(
        result.returncode, f'PyTorch/MPS probe failed ({result.returncode})')


def neural_ready(python):
    return neural_error(python) is None


def full_hd(info):
    """Fit low-resolution content into an oriented 1080p canvas, never shrink larger inputs."""
    w, h = info['width'], info['height']
    ratio = info.get('pixelAspect', 1)
    if min(w, h) >= 1080 or max(w, h) > 1920:
        return None
    width, height = (1920, 1080) if w * ratio >= h else (1080, 1920)
    factor = min(width / (w * ratio), height / h)
    inner = [max(2, round(side * factor / 2) * 2) for side in (w * ratio, h)]
    neural = (ratio == 1 and info.get('regular') and not info.get('hdr')
              and 96 <= min(w, h) <= 480 and w * height == h * width
              and bool(fast_size(info)) and neural_ready(FAST_PYTHON))
    return dict(size=[width, height], fit=inner, neural=bool(neural))


def hd_filter(plan, original=False):
    w, h = plan['fit']
    width, height = plan['size']
    chain = f'scale={w}:{h}:flags=bicubic+accurate_rnd,setsar=1'
    if not original:
        chain += ',unsharp=5:5:0.30:5:5:0'
    return chain + f',pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black'


def auto_frame(path, second, original=False):
    plan = full_hd(probe(path))
    if not plan:
        raise ValueError('Not a low resolution input')
    if plan['neural'] and not original:
        try:
            return fast_frame(path, second, 'faithful')
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    return frame(path, second, 0, custom=hd_filter(plan, original))


def auto_export(path, target, update, *, require_ai=False):
    if require_ai:
        neural_error.cache_clear()
    info = probe(path)
    plan = full_hd(info)
    if not plan:
        raise ValueError('Not a low resolution input')
    if require_ai and not plan['neural']:
        raise ValueError(neural_error(FAST_PYTHON) or 'Unsupported AI input or missing model')

    def verify(file):
        result = probe(file)
        if [result['width'], result['height']] != plan['size'] or abs(result['duration'] - info['duration']) > .1:
            raise ValueError('Unexpected video dimensions or duration')
    with tempfile.TemporaryDirectory(dir=Path(target).parent) as folder:
        tmp = Path(folder) / 'hd.mp4'
        method = 'ffmpeg'
        if plan['neural']:
            try:
                fast_export(path, tmp, update, 'faithful')
                verify(tmp)
                method = 'faithful'
            except (ValueError, OSError, subprocess.SubprocessError):
                if require_ai:
                    raise
                tmp.unlink(missing_ok=True)
                update(0)
        if method == 'ffmpeg':
            export(path, tmp, 0, 1, update, custom=hd_filter(plan))
            verify(tmp)
        os.link(tmp, target)
    return dict(method=method, size=plan['size'])
