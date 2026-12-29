"""Probability that a flow vector is right, learned from known motion.

A logistic model on local evidence, fitted on 12 CC videos with synthetic camera and
object motion at five compression levels. It replaces a formula that gave 0.8 to 0.9 to
vectors that were more than half a pixel off.
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

LIMITS = (.10, .25, .50)


@lru_cache(1)
def _model():
    data = json.loads((Path(__file__).parents[1]/'models/v3-trust.json').read_text())
    return tuple(np.array(data[k], 'f') for k in ('mean', 'std', 'weights'))


def _g(x, s):
    return cv.GaussianBlur(x, (0, 0), s)


def _gradient(y):
    return cv.Sobel(y, 5, 1, 0)/8, cv.Sobel(y, 5, 0, 1)/8


def _census(y):
    return np.stack([np.roll(y, (i, j), (0, 1)) > y+1 for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])


def evidence(a, b, f, r):
    """Nine local features for the flow f from a to b with reverse flow r."""
    y, x = np.indices(a.shape, dtype='f')
    p = (np.stack([x, y], -1)+f).astype('f')
    w = cv.remap(b, p, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    back = cv.remap(r.astype('f'), p, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    cycle = np.linalg.norm(f+back, axis=2)
    sa, sw = _g(a, .8), _g(w, .8)
    d = sa-sw
    residual = _g(np.abs(d-cv.blur(d, (31, 31))), 2)
    ma, mw = _g(a, 2), _g(w, 2)
    va, vw = np.maximum(_g(a*a, 2)-ma*ma, 0), np.maximum(_g(w*w, 2)-mw*mw, 0)
    ncc = (_g(a*w, 2)-ma*mw+2)/np.sqrt((va+2)*(vw+2))
    gx, gy = _gradient(sa)
    hx, hy = _gradient(sw)
    xx, xy, yy = _g(gx*gx, 2), _g(gx*gy, 2), _g(gy*gy, 2)
    # Small when the patch is flat or a single edge, where motion is not determined.
    corner = np.maximum((xx+yy)/2-np.sqrt(((xx-yy)/2)**2+xy*xy), 0)
    turn = _g(gx*hx+gy*hy, 2)/(np.sqrt((xx+yy)*_g(hx*hx+hy*hy, 2))+1)
    bend = np.sqrt(sum(np.square(g) for i in (0, 1) for g in _gradient(f[..., i].astype('f'))))
    edge = _g(cv.dilate(bend, np.ones((7, 7))), 1)
    census = _g((_census(sa) != _census(sw)).mean(0).astype('f'), 2)
    noise = np.median(residual)
    return np.stack([np.log(cycle+.02), np.log(residual+.2), ncc, .5*np.log(corner+.05), turn,
                     np.log(edge+.01), census, np.full_like(a, np.log(noise+.2)),
                     np.log(residual/(np.sqrt(corner)+.3)+.02)], -1)


def probabilities(a, b, f, r):
    """(H, W, 3): chance that the error of f is below 0.10, 0.25 and 0.50 px."""
    mean, std, weights = _model()
    z = np.clip((evidence(a, b, f, r)-mean)/std, -4, 4).reshape(-1, len(mean))
    i, j = np.triu_indices(len(mean))
    # The products are summed as z W z to avoid storing 45 maps.
    out = []
    for w in weights.T:
        square = np.zeros((len(mean),)*2, 'f')
        square[i, j] = w[1+len(mean):]
        out.append(w[0]+z@w[1:1+len(mean)]+((z@square)*z).sum(1))
    p = 1/(1+np.exp(-np.clip(np.stack(out, -1), -30, 30)))
    return np.maximum.accumulate(p, -1).reshape(*a.shape, 3).astype('f')


def spread(p):
    """Expected registration error per axis in pixels, for the phase measure."""
    a, b, c = p[..., 0], p[..., 1], p[..., 2]
    return (.06*a+.17*(b-a)+.37*(c-b)+1.*(1-c))/1.25
