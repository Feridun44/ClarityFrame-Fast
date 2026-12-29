"""ClarityFrame animation: motion-guided luma restoration and AnimeVideo v3."""
from fractions import Fraction
from itertools import islice
from pathlib import Path
import subprocess
import sys

import cv2 as cv
import numpy as np

from engine import FF, probe, resized
from hizli.akis import akis_bul, KESME
from hizli.detail9 import gan


def contribution(current, neighbor):
    """Return directional deblur and aligned detail only on reversible motion."""
    rgb, y, grid = current
    if neighbor is None or min(y.shape) < 32:
        return 0
    other, z, _ = neighbor
    flow = akis_bul(rgb, other)
    if flow[0, 0, 0] == KESME:
        return 0
    reverse = akis_bul(other, rgb)
    if reverse[0, 0, 0] == KESME:
        return 0
    pos = grid + flow
    back = cv.remap(reverse, pos, None, cv.INTER_LINEAR)
    speed = cv.magnitude(*cv.split(flow))
    residual = np.square(flow + back).sum(axis=2)
    valid = ((pos[..., 0] >= 0) & (pos[..., 1] >= 0) &
             (pos[..., 0] <= y.shape[1]-1) & (pos[..., 1] <= y.shape[0]-1))
    aligned = cv.remap(z, pos, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    error = cv.blur(np.abs(y-aligned), (5, 5))
    trust = valid * np.exp(-residual/5 - (error/20)**2)
    # Model a short exposure along the measured trajectory, never across it.
    offset = flow * np.minimum(.22, 3.5/(speed+.001))[..., None]
    smear = .4*y
    for t in (-1., -.5, .5, 1.):
        smear += .15*cv.remap(y, grid+t*offset, None, cv.INTER_LINEAR,
                               borderMode=cv.BORDER_REPLICATE)
    # Sharply defined edges need less correction. Borrow only the extra band
    # from the neighbor when its polarity matches the local contour.
    band = y - cv.GaussianBlur(y, (0, 0), 1.25)
    detail = aligned - cv.GaussianBlur(aligned, (0, 0), 1.25)
    extra = np.where((detail*band > 0) & (np.abs(detail) > np.abs(band)), detail-band, 0)
    motion = np.clip((speed-1)/5, 0, 1)
    return trust*motion*(.95*(y-smear)/(1+(band/22)**2) + .30*np.clip(extra, -8, 8))


def prepare(image):
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    grid = np.stack(np.indices(y.shape, dtype=np.float32)[::-1], axis=-1)
    return rgb, y, grid


def restore(images):
    prev = None
    it = iter(images)
    frame = next(it, None)
    if frame is None:
        return
    current = prepare(frame)
    while True:
        after = next(it, None)
        nxt = prepare(after) if after is not None else None
        delta = contribution(current, prev) + contribution(current, nxt)
        correction = np.clip(.5*delta, -9, 9)
        yield np.clip(frame.astype(np.float32) + np.asarray(correction)[..., None] + .5,
                      0, 255).astype(np.uint8)
        if nxt is None:
            break
        prev, current, frame = current, nxt, after


def upscale(images, weights=None):
    if weights is None:
        frames = restore(images)
    else:
        from hizli.anim2 import restore as learned_restore
        frames = learned_restore(images, weights)
    while batch := list(islice(frames, 8)):
        for low, high in zip(batch, gan(batch, 'realesr-animevideov3')):
            source = cv.resize(low, high.shape[1::-1], interpolation=cv.INTER_LANCZOS4)
            mix = cv.addWeighted(high, .86, source, .14, 0)
            yield cv.addWeighted(mix, 1.24, cv.GaussianBlur(mix, (0, 0), 1.65), -.24, 0)


def export(source, target, goal, second=None, weights=None, auto=False, *, renderer=None):
    from hizli.infer import akislar
    meta = probe(source)
    w, h = meta['width'], meta['height']
    streams = akislar(source)
    video = next(s for s in streams if s['codec_type'] == 'video' and not s['disposition']['attached_pic'])
    audio = next((s for s in streams if s['codec_type'] == 'audio'), {})
    fps = video['avg_frame_rate']
    rate = float(Fraction(fps))
    color = 'in_color_matrix=bt709:' if video.get('color_space', 'unknown') == 'unknown' else ''
    read = FF + ['-i', str(source), '-map', '0:V:0', '-vf',
                 f'scale={color}flags=accurate_rnd+full_chroma_int', '-fps_mode', 'cfr',
                 '-r', fps, '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    write = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
             '-s', f'{4*w}x{4*h}', '-r', fps, '-i', '-'] + FF[4:] + ['-i', str(source)]
    targets = [(goal, target)]
    if second:
        targets.append((2160, second))
    for short, path in targets:
        width, height = resized(w, h, short)
        write += ['-map', '0:v', '-map', '1:a:0?', '-vf',
                  f'scale={width}:{height}:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1,format=yuv420p'
                  ',setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                  '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '13',
                  '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                  '-c:a', 'copy' if audio.get('codec_name') in ('aac','mp3','ac3','opus') else 'aac',
                  '-movflags', '+faststart', str(path)]
    with subprocess.Popen(read, stdout=subprocess.PIPE) as r, subprocess.Popen(write, stdin=subprocess.PIPE) as writer:
        raw = iter(lambda: r.stdout.read(w*h*3), b'')
        images = (np.frombuffer(buf, np.uint8).reshape(h, w, 3) for buf in raw)
        if renderer is not None:
            frames = renderer(images)
        elif auto:
            from hizli.maximum import maximum
            frames = maximum(images, local_peak=True)
        else:
            frames = upscale(images, weights)
        for i, frame in enumerate(frames, 1):
            writer.stdin.write(frame.tobytes())
            print(f'sure={i/rate}', flush=True)
        writer.stdin.close()
        if writer.wait() or r.wait():
            raise ValueError('Animation export failed')


if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]),
           weights=Path(sys.argv[4]) if len(sys.argv) > 4 else None)
