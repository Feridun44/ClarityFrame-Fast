"""Evidence based multi-frame stage after the one-button pipeline. Experimental.

Camera and object motion are aligned separately, every reliable neighbor within `radius`
is used, and the correction is held steady along the motion. No generative model.
"""
from collections import deque
from itertools import islice, tee

import cv2 as cv
import numpy as np
import torch

from hizli.v2 import gray, planes, refs_for, temporal, resize
from hizli.v2_geometry import reconstruct
from hizli.v3_align import Aligner, align

CUT = 36
FULL = dict(steps=5)
QUICK = dict(steps=3, rate=1.6)


def fineness(y):
    """Finest detail relative to the next band. Falls when the exposure was blurred."""
    a, b = cv.GaussianBlur(y, (0, 0), .7), cv.GaussianBlur(y, (0, 0), 1.4)
    return float((y-a).std()/((a-b).std()+.1))


def sharp_enough(frames):
    """0 for blurred input, 1 for normal input. Ramp starts at the split of 12 training clips.

    The observation model has no exposure blur, so it must not act on such frames.
    """
    return float(np.clip((np.mean([fineness(y) for y in frames])-.74)/.16, 0, 1))


def tensors(y):
    """Squared gradients (xx, xy, yy) of the finest band and of the next one."""
    a, b, c = (cv.GaussianBlur(y, (0, 0), s) for s in (.5, 1., 2.))
    out = []
    for d in (a-b, b-c):
        gx, gy = cv.Sobel(d, 5, 1, 0)/8, cv.Sobel(d, 5, 0, 1)/8
        out += [gx*gx, gx*gy, gy*gy]
    return np.stack(out, -1).astype('f')


def fineness_range(mean, sigma, turns=6):
    """Lowest and highest directional fineness around every pixel."""
    level = mean.mean((0, 1))
    near = cv.GaussianBlur(mean, (0, 0), sigma)
    values = []
    for t in np.pi*np.arange(turns)/turns:
        k = np.array([np.cos(t)**2, 2*np.cos(t)*np.sin(t), np.sin(t)**2], 'f')
        top, bottom = near[..., :3]@k, near[..., 3:]@k
        prior = (level[:3]@k)/(level[3:]@k+1e-4)
        # Areas without texture lean on the whole frame.
        values.append(np.sqrt(np.maximum(top+.2*prior, 0)/(np.maximum(bottom, 0)+.2)))
    return np.min(values, 0), np.max(values, 0)


def sharp_map(frames, sigma=10):
    """1 where the input is sharp, 0 where the finest detail is missing in some direction.

    Works on luma frames or their `tensors`. The threshold 0.78 was chosen on 12 training
    sources. Natural softness also counts as not sharp here, see `exposure_map`.
    """
    mean = np.mean([tensors(y) if y.ndim == 2 else y for y in frames], 0)
    low = fineness_range(mean, sigma)[0]
    return cv.GaussianBlur(np.clip((low-.72)/.12, 0, 1), (0, 0), 3).astype('f')


def exposure_map(frames):
    """1 where motion during the exposure blurred the input.

    An exposure cuts detail along one direction, soft focus along all of them. The direction
    is judged over a third of the frame, because small windows are too noisy. On 12 training
    sources this keeps 92 % of the blurred pixels and flags 2 % of sharp and 10 % of soft
    ones. A small moving object in a sharp scene can be missed.
    """
    frames = [tensors(y) if y.ndim == 2 else y for y in frames]
    mean = np.mean(frames, 0)
    h, w = mean.shape[:2]
    # OpenCV takes at most four channels here unless the size divides evenly.
    size = (max(w//4, 1), max(h//4, 1))
    small = np.dstack([cv.resize(part, size, interpolation=cv.INTER_AREA) for part in (mean[..., :3], mean[..., 3:])])
    low, high = fineness_range(small, min(h, w)/12)
    directed = np.clip((.94-low/high)/.08, 0, 1).astype('f')
    return (1-sharp_map(frames))*cv.resize(directed, (w, h), interpolation=cv.INTER_LINEAR)


def correct(y, image, refs, work=2, device='cpu', aligner=align, gate='global', measure='information',
            solver=FULL):
    """Luma change for `image`, solved at `work` times the LR size."""
    if gate not in ('global', 'local'):
        raise ValueError(gate)
    frames = [y, *[a for _, a in refs]]
    amount = sharp_map(frames) if gate == 'local' else sharp_enough(frames)
    if not refs or not np.any(amount):
        return np.zeros(image.shape[:2], 'f')
    info, detail, obs, flows, trust = planes(y, refs, top=len(refs), measure=measure, aligner=aligner)
    if not obs:
        return np.zeros(image.shape[:2], 'f')
    size = (y.shape[1]*work, y.shape[0]*work)
    start = cv.resize(gray(image), size, interpolation=cv.INTER_AREA)
    new = reconstruct(start, obs, flows, trust, scale=work, prior=.12, tolerance=2, device=device, **solver)
    change = resize(detail, start)+resize(info['reliability'], start)*np.clip(new-start, -8, 8)
    change = cv.resize(np.clip(change, -12, 12), image.shape[1::-1], interpolation=cv.INTER_CUBIC)
    if gate == 'local':
        amount = cv.resize(amount, image.shape[1::-1], interpolation=cv.INTER_LINEAR)
    return amount*change


def refine(sources, outputs, radius=3, work=2, device=None, gate='global', calibrated=False,
           measure='information', solver=FULL):
    """Yield one BGR frame per pair of LR frame and upscaled frame, both BGR."""
    if radius < 0 or work < 1:
        raise ValueError('radius >= 0 and work >= 1 required')
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    pairs = ((gray(a), b) for a, b in zip(sources, outputs, strict=True))
    window = deque(islice(pairs, radius+1))
    i, last, prev = 0, None, None
    aligner = Aligner(radius*(radius+3)+1, calibrated)
    while i < len(window):
        y, image = window[i]
        q = [a for a, _ in window]
        change = correct(y, image, list(refs_for(q, i, radius)), work, device, aligner, gate, measure, solver)
        out = np.clip(np.rint(image+change[..., None]), 0, 255).astype('uint8')
        if last is not None and np.abs(y-last).mean() <= CUT:
            out = temporal(out, prev, y, last, aligner=aligner)
        yield out
        last, prev = y, out
        if i == radius:
            window.popleft()
        else:
            i += 1
        window.extend(islice(pairs, 1))


def maximum_v3(images):
    """Current one-button pipeline followed by the evidence stage."""
    from hizli.maximum import maximum
    left, right = tee(images)
    return refine(left, maximum(right, local_peak=True))


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from hizli.animation import export
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--height', type=int, default=1080)
    args = parser.parse_args()
    export(args.source, args.target, args.height, renderer=maximum_v3)
