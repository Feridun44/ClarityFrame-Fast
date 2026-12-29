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


def fineness(y):
    """Finest detail relative to the next band. Falls when the exposure was blurred."""
    a, b = cv.GaussianBlur(y, (0, 0), .7), cv.GaussianBlur(y, (0, 0), 1.4)
    return float((y-a).std()/((a-b).std()+.1))


def sharp_enough(frames):
    """0 for blurred input, 1 for normal input. Ramp starts at the split of 12 training clips.

    The observation model has no exposure blur, so it must not act on such frames.
    """
    return float(np.clip((np.mean([fineness(y) for y in frames])-.74)/.16, 0, 1))


def correct(y, image, refs, work=2, device='cpu', aligner=align):
    """Luma change for `image`, solved at `work` times the LR size."""
    amount = sharp_enough([y, *[a for _, a in refs]])
    if not refs or amount == 0:
        return np.zeros(image.shape[:2], 'f')
    info, detail, obs, flows, trust = planes(y, refs, top=len(refs), measure='information', aligner=aligner)
    if not obs:
        return np.zeros(image.shape[:2], 'f')
    size = (y.shape[1]*work, y.shape[0]*work)
    start = cv.resize(gray(image), size, interpolation=cv.INTER_AREA)
    new = reconstruct(start, obs, flows, trust, scale=work, steps=5, prior=.12, tolerance=2, device=device)
    change = resize(detail, start)+resize(info['reliability'], start)*np.clip(new-start, -8, 8)
    change = cv.resize(np.clip(change, -12, 12), image.shape[1::-1], interpolation=cv.INTER_CUBIC)
    return amount*change


def refine(sources, outputs, radius=3, work=2, device=None):
    """Yield one BGR frame per pair of LR frame and upscaled frame, both BGR."""
    if radius < 0 or work < 1:
        raise ValueError('radius >= 0 and work >= 1 required')
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    pairs = ((gray(a), b) for a, b in zip(sources, outputs, strict=True))
    window = deque(islice(pairs, radius+1))
    i, last, prev = 0, None, None
    aligner = Aligner(radius*(radius+3)+1)
    while i < len(window):
        y, image = window[i]
        q = [a for a, _ in window]
        change = correct(y, image, list(refs_for(q, i, radius)), work, device, aligner)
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
