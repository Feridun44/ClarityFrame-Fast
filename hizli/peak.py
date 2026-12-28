"""Scene-local peak quality transfer with a learned, bounded detail gain."""
from collections import deque
from itertools import islice
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from hizli.akis import akis_bul, KESME

WEIGHTS = Path(__file__).resolve().parents[1] / 'models/peak.json'


def band(y):
    return y - cv.GaussianBlur(y, (0, 0), 1.5)


def sample(frame):
    y = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    return frame, y, float(band(y.astype('f')).std())


def signals(window, i, adjacent=None):
    center, gray, score = window[i]
    y = gray.astype('f')
    detail = band(y)
    rgb = cv.cvtColor(center, cv.COLOR_BGR2RGB)
    h, w = y.shape
    grid = np.stack(np.indices(y.shape, dtype='f')[::-1], -1)
    total = np.zeros_like(y)
    weight = np.full_like(y, .35)
    for side in (range(i-1, -1, -1), range(i+1, len(window))):
        if not side:
            continue
        peak = max(side, key=lambda j: window[j][2] - .004*score*abs(j-i))
        for j in dict.fromkeys((peak, side[0])):
            other, lum, sharp = window[j]
            ref = cv.cvtColor(other, cv.COLOR_BGR2RGB)
            cached = adjacent.pop('reverse', None) if adjacent is not None and j == i-1 else None
            if cached is None:
                f = akis_bul(rgb, ref)
                if f[0,0,0] == KESME:
                    continue
                back = akis_bul(ref, rgb)
            else:
                f, back = cached
            if adjacent is not None and j == i+1:
                adjacent['reverse'] = (back, f)
            if f[0,0,0] == KESME or back[0,0,0] == KESME:
                continue
            pos = grid + f
            cycle = f + cv.remap(back, pos, None, cv.INTER_LINEAR)
            aligned = cv.remap(lum, pos, None, cv.INTER_CUBIC,
                               borderMode=cv.BORDER_REPLICATE).astype('f')
            coarse = cv.GaussianBlur(aligned-y, (0,0), 2.5)
            trust = np.exp(-np.square(cycle).sum(2)/.8 - np.square(coarse/7))
            trust[(pos[...,0]<0)|(pos[...,0]>w-1)|(pos[...,1]<0)|(pos[...,1]>h-1)] = 0
            trust *= np.clip(sharp/max(score, .001), .5, 2)**2
            total += trust * (band(aligned)-detail)
            weight += trust
    delta = np.clip(total/weight, -14, 14)
    # Separate reinforcement from attenuation using local agreement.
    agreement = cv.blur(detail*delta, (5,5))
    gain = np.clip(.5 + agreement/(cv.blur(detail*detail, (5,5))+4), 0, 1)
    return delta*(1-gain), delta*gain


def bins(gray, delta):
    """Index 8x8 cells by relative change and directional agreement."""
    detail = band(gray.astype('f'))
    energy = cv.blur(detail*detail,(9,9))+4
    change = cv.blur(delta*delta,(9,9))+.01
    corr = cv.blur(delta*detail,(9,9))/np.sqrt(energy*change)
    row = np.clip(4+4*corr,0,7).astype(np.int32)
    col = np.clip(np.sqrt(change/energy)*8,0,7).astype(np.int32)
    return 8*row+col


def transfer(frames, weights, radius=12):
    """Input must be one scene. Buffer at most 2*radius+1 frames."""
    if radius < 1:
        raise ValueError('positive radius required')
    weights = np.asarray(weights,dtype=np.float32)
    stream = map(sample, frames)
    window = deque(islice(stream, radius+1))
    i = 0
    adjacent = {}
    while i < len(window):
        a, b = signals(window, i, adjacent)
        if len(weights) == 64:
            delta = a+b
            change = weights[bins(window[i][1],delta)]*delta
        else:
            change = np.clip(weights[0]*a + weights[1]*b, -14, 14)
        yield np.clip(np.rint(window[i][0]+change[...,None]),0,255).astype('uint8')
        if i == radius:
            window.popleft()
        else:
            i += 1
        new = next(stream, None)
        if new is not None:
            window.append(new)


def learned(local=False, *, motion=False):
    path = WEIGHTS.with_name('peak-local.json') if local else WEIGHTS
    if motion:
        path = WEIGHTS.with_name("peak-motion.json")
    weights = json.loads(path.read_text())['weights']
    if len(weights) != (64 if local or motion else 2) or not all(0 <= v <= 1 for v in weights):
        raise ValueError('Invalid peak gains')
    return weights


if __name__ == '__main__':
    import argparse
    from hizli.animation import export
    from hizli.maximum import maximum
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--local',action='store_true')
    modes.add_argument('--motion',action='store_true')
    args = parser.parse_args()
    cv.setNumThreads(2)
    export(args.source, args.target, 1080, renderer=lambda seq: maximum(seq, peak="motion" if args.motion else True, local_peak=args.local))
