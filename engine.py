import json
import math
import subprocess
from pathlib import Path

FF = ['ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file',
      '-format_whitelist', 'mov,matroska,webm,avi,mpegts,mpeg']


def probe(path):
    try:
        info = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
            '-format_whitelist', FF[-1], '-select_streams', 'V:0',
            '-show_entries', 'stream=width,height:format=duration',
            '-of', 'json', str(path)], stderr=subprocess.DEVNULL, timeout=30))
        duration = float(info['format']['duration'])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError()
        return dict(info['streams'][0], duration=duration)
    except (KeyError, IndexError, subprocess.SubprocessError) as error:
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


def frame(path, second, strength, scale=1):
    return subprocess.check_output(FF + ['-ss', str(second), '-i', str(path),
        '-map', '0:V:0', '-frames:v', '1', '-vf', filters(strength, scale)
        + ",scale='min(iw,1600)':-2", '-q:v', '2', '-c:v', 'mjpeg',
        '-f', 'image2pipe', '-'], timeout=60)


def export(path: Path, target: Path, strength, scale, update):
    command = FF + ['-i', str(path), '-map', '0:V:0', '-map', '0:a:0?',
        '-vf', filters(strength, scale), '-c:v', 'libx264', '-preset', 'fast',
        '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
        '-movflags', '+faststart', '-progress', 'pipe:1', '-n', str(target)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            if line.startswith('out_time_us=') and line[12:].strip().isdigit():
                update(int(line[12:]) / 1e6)
        if process.wait():
            raise ValueError('Encoding failed')
