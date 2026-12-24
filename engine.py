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
            '-show_entries', 'stream=width,height,duration,start_time'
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
        # FFmpeg applies quarter-turn display rotation on decode; other angles keep the canvas.
        if abs(round(float(rotation))) % 180 == 90:
            width, height = height, width
        return dict(width=width, height=height, duration=duration)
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
    if not math.isfinite(second) or second < 0:
        raise ValueError()
    chain = filters(strength, scale) + ",scale='min(iw,1600)':-2"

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

    for before, after in plans():
        result = grab(before, after)
        if not result.returncode and result.stdout:
            return result.stdout
        # Only "nothing decoded" moves on. Older FFmpeg exits 0 with no output,
        # newer reports that no packets arrived; other errors stay errors.
        if result.returncode and b'received no packets' not in result.stderr:
            raise subprocess.CalledProcessError(result.returncode, 'ffmpeg', stderr=result.stderr)
    raise ValueError('No video frame')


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
