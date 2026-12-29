"""Two-scale generative restoration, isolated from the Core ML modes."""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from engine import D9, FF, probe, resized


def gan(images, model='realesrgan-x4plus'):
    """Bound on-disk intermediates to one small batch."""
    with tempfile.TemporaryDirectory() as folder:
        src, dst = Path(folder) / 'in', Path(folder) / 'out'
        src.mkdir()
        dst.mkdir()
        for i, image in enumerate(images):
            if not cv.imwrite(str(src / f'{i}.png'), image):
                raise OSError('Cannot write frame')
        subprocess.run([str(D9 / 'realesrgan-ncnn-vulkan'), '-i', str(src), '-o', str(dst),
                        '-m', str(D9 / 'models'), '-n', model, '-s', '4',
                        '-t', '256', '-j', '1:1:1', '-f', 'png'], check=True, stderr=subprocess.PIPE)
        for i, image in enumerate(images):
            out = cv.imread(str(dst / f'{i}.png'))
            if out is None or out.shape[:2] != tuple(4*x for x in image.shape[:2]):
                raise ValueError('Incomplete Real-ESRGAN output')
            yield out


def pairs(reader, w, h):
    """Only tiny inputs need the second restoration pass."""
    from itertools import islice
    raw = iter(lambda: reader.read(w*h*3), b'')
    while batch := list(islice(raw, 8 if min(w, h) < 240 else 2)):
        small = [np.frombuffer(b, np.uint8).reshape(h, w, 3) for b in batch]
        if min(w, h) < 240:
            bases = list(gan(small))
            mid = [cv.resize(a, resized(w, h, 270), interpolation=cv.INTER_AREA) for a in bases]
            yield from zip(bases, gan(mid))
        else:
            for image, restored in zip(small, gan(small)):
                yield image, restored


def compose(base, high, size):
    """Keep the first pass texture and the second pass contours."""
    def scale(a):
        mode = cv.INTER_AREA if min(a.shape[:2]) > min(size) else cv.INTER_LANCZOS4
        return cv.resize(a, size, interpolation=mode)

    img = cv.addWeighted(scale(high), .68, scale(base), .32, 0)
    y = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    fine = y.astype(np.float32) - cv.GaussianBlur(y, (0, 0), 1.45)
    contrast = y.astype(np.float32) - cv.GaussianBlur(y, (0, 0), 6)
    boost = np.clip(.72*fine + .18*contrast, -12, 12)
    return np.clip(img + boost[..., None], 0, 255).astype(np.uint8)


def stabilize(current, other):
    from hizli.akis import akis_bul
    small, image = current
    if other is None or min(small.shape[:2]) < 16:
        return 0
    flow = akis_bul(small, other[0])
    if flow[0, 0, 0] >= 1000:
        return 0
    h, w = image.shape[:2]
    grid = cv.resize(flow, (w, h))
    grid[..., 0] = grid[..., 0]*(w/small.shape[1]) + np.arange(w, dtype=np.float32)
    grid[..., 1] = grid[..., 1]*(h/small.shape[0]) + np.arange(h, dtype=np.float32)[:, None]
    aligned = cv.remap(other[1], grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    error = cv.blur(cv.absdiff(image, aligned).mean(2, dtype=np.float32), (5, 5))
    weight = .29 / (1 + (error/13)**2)
    return (aligned.astype(np.float32) - image) * weight[..., None]


def render(frames, size):
    prev = cur = None
    for base, high in frames:
        nxt = (cv.cvtColor(cv.resize(base, resized(*size, 180), interpolation=cv.INTER_AREA),
                           cv.COLOR_BGR2RGB), compose(base, high, size))
        if cur is not None:
            yield np.rint(cur[1].astype(np.float32) + stabilize(cur, prev) + stabilize(cur, nxt)).astype(np.uint8)
        prev, cur = cur, nxt
    if cur is not None:
        yield np.rint(cur[1].astype(np.float32) + stabilize(cur, prev)).astype(np.uint8)


def export(source, target):
    from fractions import Fraction
    from hizli.infer import akislar
    meta = probe(source)
    w, h = meta['width'], meta['height']
    size = resized(w, h, 1080)
    streams = akislar(source)
    video = next(s for s in streams if s['codec_type'] == 'video' and not s['disposition']['attached_pic'])
    audio = next((s for s in streams if s['codec_type'] == 'audio'), {})
    fps = video['avg_frame_rate']
    color = 'in_color_matrix=bt709:' if video.get('color_space', 'unknown') == 'unknown' else ''
    read = FF + ['-i', str(source), '-map', '0:V:0', '-vf',
                 f'scale={color}flags=accurate_rnd+full_chroma_int', '-fps_mode', 'cfr',
                 '-r', fps, '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    write = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
             '-s', f'{size[0]}x{size[1]}', '-r', fps, '-i', '-'] + FF[4:] + [
             '-i', str(source), '-map', '0:v', '-map', '1:a:0?',
             '-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p'
             ',setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
             '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '13', '-color_primaries', 'bt709',
             '-color_trc', 'bt709', '-colorspace', 'bt709', '-c:a',
             'copy' if audio.get('codec_name') in ('aac', 'mp3', 'ac3', 'opus') else 'aac',
             '-movflags', '+faststart', str(target)]
    with subprocess.Popen(read, stdout=subprocess.PIPE) as reader, subprocess.Popen(write, stdin=subprocess.PIPE) as writer:
        frames = pairs(reader.stdout, w, h)
        for i, frame in enumerate(render(frames, size), 1):
            writer.stdin.write(frame.tobytes())
            print(f'sure={i/float(Fraction(fps))}', flush=True)
        writer.stdin.close()
        if writer.wait() or reader.wait():
            raise ValueError('FFmpeg failed')


if __name__ == '__main__':
    export(*map(Path, sys.argv[1:]))
