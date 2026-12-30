"""Reject a complete experimental shot when repeated synthesis amplifies texture.

The control is a single-generation render of the same source, never a reference
or competitor video. Never use a previously enhanced result as a control.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np


def energy(image):
    y = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.std(y - cv.GaussianBlur(y, (0, 0), 2)))


def unstable(ratios):
    if not ratios or not all(math.isfinite(v) for v in ratios):
        raise ValueError('Expected finite detail ratios')
    # A single large spike or two successive inflated keyframes reject the shot.
    return max(ratios) > 1.65 or any(min(x, y) > 1.30 for x, y in zip(ratios, ratios[1:]))


def inspect(control, candidate, first=2, step=16):
    if first < 0 or step <= 0:
        raise ValueError('Invalid keyframe interval')
    a, b = (cv.VideoCapture(str(path)) for path in (control, candidate))
    try:
        if not a.isOpened() or not b.isOpened() or abs(a.get(5) - b.get(5)) > .001:
            raise ValueError('Expected synchronized clips')
        n = 0
        ratios = []
        while True:
            ok, x = a.read()
            match, y = b.read()
            if ok != match or (ok and x.shape != y.shape):
                raise ValueError('Mismatched shots')
            if not ok:
                break
            if n >= first and (n-first) % step == 0:
                ratios.append((energy(y) + .5) / (energy(x) + .5))
            n += 1
        if n != int(a.get(cv.CAP_PROP_FRAME_COUNT)) or n != int(b.get(cv.CAP_PROP_FRAME_COUNT)):
            raise ValueError('Incomplete decode')
        return dict(frames=n, ratios=ratios, rejected=unstable(ratios))
    finally:
        a.release()
        b.release()


if __name__ == '__main__':
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('control', 'candidate', 'output'):
        p.add_argument(key, type=Path)
    p.add_argument('--first', type=int, default=2)
    p.add_argument('--step', type=int, default=16)
    args = p.parse_args()
    result = inspect(args.control, args.candidate, args.first, args.step)
    selected = args.control if result['rejected'] else args.candidate
    with selected.open('rb') as source, args.output.open('xb') as output:
        shutil.copyfileobj(source, output)
    print(json.dumps(result))
