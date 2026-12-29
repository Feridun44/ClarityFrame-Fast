"""Camera motion first, local motion only where the image asks for it.

LK and RANSAC give the camera, DIS measures what is left, Lucas-Kanade steps refine it. A pixel leaves the camera model when the local flow explains it better by
more than the noise of this pair, not by a fixed distance in pixels.
"""
import cv2 as cv
import numpy as np

from hizli.v2_geometry import register, dense
from hizli.v3_trust import probabilities


def _grid(shape):
    return np.stack(np.indices(shape, dtype='f')[::-1], -1)


def _warp(y, p):
    return cv.remap(y, p.astype('f'), None, cv.INTER_CUBIC if y.ndim == 2 else cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE)


def _cost(a, b, p):
    """Local mean absolute difference, brightness offset removed."""
    d = cv.GaussianBlur(a-_warp(b, p), (0, 0), .8)
    d -= cv.blur(d, (31, 31))
    return cv.GaussianBlur(np.abs(d), (0, 0), 2.5)


def camera(a, b):
    """Affine camera motion a to b. ECC was worse than this once an object moved."""
    m = register(a, b, 'lk')
    return np.eye(2, 3, dtype='f') if m is None or not np.isfinite(m).all() else m.astype('f')


def _refine(a, b, f, steps=2):
    """Lucas-Kanade steps on a dense flow with a smooth window."""
    at = _grid(a.shape)
    for _ in range(steps):
        w = cv.GaussianBlur(_warp(b, at+f), (0, 0), .8)
        s = cv.GaussianBlur(a, (0, 0), .8)
        gx, gy = cv.Sobel(w+s, 5, 1, 0)/16, cv.Sobel(w+s, 5, 0, 1)/16
        xx, xy, yy, tx, ty = (cv.GaussianBlur(q, (0, 0), 4) for q in (gx*gx, gx*gy, gy*gy, gx*(s-w), gy*(s-w)))
        reg = 1.
        det = (xx+reg)*(yy+reg)-xy*xy
        d = np.stack([((yy+reg)*tx-xy*ty)/det, ((xx+reg)*ty-xy*tx)/det], -1)
        f = f+np.clip(d, -.5, .5)
    return f


def flow(a, b, margin=1.):
    """Flow from a to b in pixels of a, and the map of locally moving pixels."""
    at, cam = _grid(a.shape), dense(camera(a, b), a.shape)
    still = np.clip(_warp(b, at+cam), 0, 255)
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rest = dis.calc(np.rint(a).astype('uint8'), np.rint(still).astype('uint8'), None)
    local = rest+_warp(cam, at+rest)
    # The decision uses the plain flow. The refined one also fits compression noise.
    one, two = _cost(a, b, at+cam), _cost(a, b, at+local)
    noise = np.median(np.minimum(one, two))
    moving = cv.GaussianBlur(((one-two) > margin*noise+.1).astype('f'), (0, 0), 2)
    moving = np.clip(moving*3-1, 0, 1)
    if moving.max() > 0:
        cam = cam+(_refine(a, b, local)-cam)*moving[..., None]
    return cam, moving


def _usable(a, b):
    return min(a.shape) >= 16 and np.abs(a-b).mean() <= 65 and not np.array_equal(a, b)


def _judge(a, b, f, r, calibrated=False):
    p = _grid(a.shape)+f
    good = ((p >= 0) & (p <= np.array(a.shape[::-1])-1)).all(2)
    cycle = np.square(f+_warp(r, p)).sum(2)
    aligned = cv.remap(b, p, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
    error = cv.blur(np.abs(cv.GaussianBlur(a-aligned, (0, 0), 1.3)), (7, 7))
    trust = good*np.exp(-cycle/1.2-(error/9)**2)
    if calibrated == 'veto':
        # Only turn down vectors that are probably off by half a pixel or more.
        trust = trust*np.clip(probabilities(a, b, f, r)[..., 2]/.5, 0, 1)
    elif calibrated:
        trust = good*probabilities(a, b, f, r)[..., 1]
    return None if trust.mean() < .1 else (f, r, aligned, trust, error)


def align(a, b, subpixel=True):
    """Same result as hizli.v2.align: flow, reverse flow, aligned b, trust, error."""
    if not _usable(a, b):
        return None
    f, r = flow(a, b)[0], flow(b, a)[0]
    if not subpixel:
        f, r = np.rint(f), np.rint(r)
    return _judge(a, b, f, r)


class Aligner:
    """align() that measures every pair of frames once. Keeps the last `size` pairs."""
    def __init__(self, size, calibrated=False):
        self.size, self.pairs, self.calibrated = size, {}, calibrated

    def __call__(self, a, b, subpixel=True):
        if not subpixel:
            return align(a, b, False)
        if not _usable(a, b):
            return None
        # The arrays are stored too, so their ids cannot be reused.
        turned = self.pairs.get((id(b), id(a)))
        if turned:
            return _judge(a, b, turned[3], turned[2], self.calibrated)
        known = self.pairs.get((id(a), id(b)))
        if not known:
            known = self.pairs[id(a), id(b)] = (a, b, flow(a, b)[0], flow(b, a)[0])
            if len(self.pairs) > self.size:
                del self.pairs[next(iter(self.pairs))]
        return _judge(a, b, *known[2:], self.calibrated)
