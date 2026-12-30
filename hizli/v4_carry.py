"""Carry generated key-frame detail to neighbouring frames along measured motion (experimental).

This is a classical optical-flow prototype inspired by sparse key-frame propagation. It is not SparkVSR.
The low frequencies always come from the frame being restored. Only fine detail is taken from a key frame,
sampled directly from that key frame so repeated resampling cannot soften it.
"""
import cv2
import numpy as np

SIGMA = 6.  # output pixels, a little under one 144p source pixel at 1080p


def low(image, sigma=SIGMA):
    return cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)


def grid(shape):
    y, x = np.indices(shape[:2], dtype=np.float32)
    return x, y


def sample(image, flow, how=cv2.INTER_LINEAR):
    x, y = grid(flow.shape)
    return cv2.remap(image, x + flow[..., 0], y + flow[..., 1], how, borderMode=cv2.BORDER_REPLICATE)


def gray(image, width):
    height = max(16, round(image.shape[0] * width / image.shape[1]))
    return cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


class Motion:
    """Dense motion from every frame to one key frame, chained first and then refined directly."""

    def __init__(self, frames, width=540):
        self.small = [gray(f, min(width, f.shape[1])) for f in frames]
        self.size = frames[0].shape[:2]
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.steps = {}

    def step(self, a, b):
        if (a, b) not in self.steps:
            self.steps[a, b] = self.dis.calc(self.small[a], self.small[b], None)
        return self.steps[a, b]

    def direct(self, a, b):
        """Flow f with frame_a(x) == frame_b(x + f)."""
        if a == b:
            return np.zeros((*self.small[a].shape, 2), np.float32)
        d = 1 if b > a else -1
        flow = self.step(a, a + d).copy()
        for i in range(a + d, b, d):
            flow = flow + sample(self.step(i, i + d), flow)
        return self.dis.calc(self.small[a], self.small[b], flow.astype(np.float32))

    def pair(self, a, b, slack=1.):
        """Full-size flow and a 0..1 forward-backward and visibility confidence."""
        forward, backward = self.direct(a, b), self.direct(b, a)
        error = np.linalg.norm(forward + sample(backward, forward), axis=2)
        height, width = forward.shape[:2]
        x, y = grid(forward.shape)
        px, py = x + forward[..., 0], y + forward[..., 1]
        inside = ((px >= 0) & (px <= width - 1) & (py >= 0) & (py <= height - 1)).astype(np.float32)
        trust = np.exp(-np.square(error / slack)) * inside
        full = cv2.resize(forward, self.size[::-1], interpolation=cv2.INTER_LINEAR)
        full *= np.float32((self.size[1] / width, self.size[0] / height))
        return full, cv2.resize(trust, self.size[::-1], interpolation=cv2.INTER_LINEAR)


def time_weight(index, key, other, blend=6):
    """One near ``key``, zero near ``other``, changing only in a short span in the middle."""
    if other is None:
        return 1.
    position = abs(index - key) - abs(other - key) / 2
    t = np.clip(.5 - position / blend, 0, 1)
    return float(t * t * (3 - 2 * t))


def carry(bases, fallback, keys, motion, sigma=SIGMA, tolerance=9., slack=1., decide=False, check=None, maps=None):
    """Return (frames, reports). ``keys`` maps frame index to a generated image of the same moment.

    ``decide`` pushes middling confidence towards yes or no, because half of two textures is neither.
    ``check(moved_key, base)`` may lower the confidence by region. Texture itself is still sampled only once.
    ``maps``, if a list, receives one confidence map per frame.
    """
    order = sorted(keys)
    if not order or order[0] < 0 or order[-1] >= len(bases):
        raise ValueError("key frames must lie inside the shot")
    detail = {k: keys[k].astype(np.float32) - low(keys[k], sigma) for k in order}
    outputs, reports = [], []
    for i, base in enumerate(bases):
        before = max((k for k in order if k <= i), default=None)
        after = min((k for k in order if k > i), default=None) if before != i else None
        ground = low(base, sigma)
        found = []
        for key, other in ((before, after), (after, before)):
            if key is None:
                continue
            flow, trust = motion.pair(i, key, slack)
            moved = sample(low(bases[key], sigma), flow)
            trust = trust * np.exp(-np.square(np.abs(moved - ground).mean(2) / tolerance))
            trust = cv2.GaussianBlur(cv2.erode(trust.astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 4)
            if check is not None:
                trust = trust * check(sample(keys[key], flow), base)
            if decide:
                t = np.clip((trust - .15) / .4, 0, 1)
                trust = t * t * (3 - 2 * t)
            found.append((time_weight(i, key, other), trust, sample(detail[key], flow, cv2.INTER_CUBIC)))
        # A trusted key keeps its place when the preferred one is hidden.
        weights = [(t + .02) * c * c for t, c, _ in found]
        total = np.sum(weights, 0) + 1e-6
        cover = np.max([c for _, c, _ in found], 0)[..., None]
        if check is not None:
            # A trusted key must not vouch for the texture of a distrusted one.
            cover = (sum(w * c for w, (_, c, _) in zip(weights, found)) / total)[..., None]
        fine = sum((w / total)[..., None] * d for w, (_, _, d) in zip(weights, found))
        spare = fallback[i].astype(np.float32) - low(fallback[i], sigma)
        outputs.append(np.clip(ground + cover * fine + (1 - cover) * spare + .5, 0, 255).astype(np.uint8))
        reports.append(float(cover.mean()))
        if maps is not None:
            maps.append(cover[..., 0].astype(np.float32))
    return outputs, reports
