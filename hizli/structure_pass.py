"""Experimental 30 fps portrait pass on two aligned, equally long local renders."""
import subprocess as sp
import argparse
import cv2 as cv
import numpy as np
from .perceptual_review import frames


def combine(guide, detail, *, protect_edges=False):
    if guide.shape != detail.shape or guide.dtype != np.uint8 or detail.dtype != np.uint8:
        raise ValueError('Expected matching BGR8 frames')
    y = cv.cvtColor(detail, cv.COLOR_BGR2GRAY).astype('f')
    base = cv.cvtColor(guide, cv.COLOR_BGR2GRAY).astype('f')
    y -= base
    residual = 1.2 * (y - cv.GaussianBlur(y, (0, 0), 1.6))
    if protect_edges:
        # Preserve guide edges when the generated residual would erase them.
        edge = base - cv.GaussianBlur(base, (0, 0), 1.6)
        strength = cv.blur(np.abs(edge), (9, 9))
        weight = strength / (strength + 2.5)
        opposed = cv.blur(edge * residual, (7, 7)) < 0
        residual *= 1 - .65 * weight * opposed
        residual += np.clip(.85 * edge, -9, 9)
    return np.clip(guide.astype('f') + residual[..., None] + .5, 0, 255).astype('uint8')


def render(guide, detail, output, count, *, protect_edges=False):
    if count <= 0:
        raise ValueError('Invalid length')
    cmd = ['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24',
           '-s','1080x1920','-r','30','-i','-','-i',detail,'-map','0:v','-map','1:a?',
           '-vf','scale=out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
           '-threads','2','-c:v','libx264','-crf','12','-preset','veryfast','-c:a','copy',
           '-movflags','+faststart',output]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        for a, b in zip(frames(guide, 0, count), frames(detail, 0, count), strict=True):
            enc.stdin.write(combine(a, b, protect_edges=protect_edges).tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Encode failed')


if __name__ == '__main__':
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('guide', 'detail', 'output'):
        p.add_argument(key)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--protect-edges', action='store_true')
    a = p.parse_args()
    render(a.guide, a.detail, a.output, a.count, protect_edges=a.protect_edges)
