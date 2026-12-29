"""V3.1, experimental: motion deblurring only where the input is blurred, then the V3 stage.

The deblurring network (DSTNet+, fine-tuned on open videos) is not part of the repository.
CLARITY_DEBLUR names a folder with the `dbis` package and `v31-deblur.pt`. Without it the
chain is V3 and a warning says so.
"""
import os
import sys
import warnings
from collections import deque
from functools import partial
from itertools import tee
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from hizli.v2 import gray, grid
from hizli.v3 import CUT, FULL, QUICK, exposure_map, refine, tensors

LUMA = np.array([.114, .587, .299], 'f')


def load_network(folder=None, device=None):
    """The network, or None when the optional files are missing."""
    folder = folder or os.environ.get('CLARITY_DEBLUR')
    if not folder:
        return None
    folder = Path(folder)
    if not (folder/'dbis').is_dir() or not (folder/'v31-deblur.pt').is_file():
        raise FileNotFoundError(f'{folder} must hold dbis/ and v31-deblur.pt')
    sys.path.append(str(folder))
    from dbis.dstnetplus import DSTNetPlus
    net = DSTNetPlus(num_feat=64, num_kernel_block=3, num_block=15, exact_dynconv=False)
    net.load_state_dict(torch.load(folder/'v31-deblur.pt', map_location='cpu', weights_only=True))
    return net.eval().to(device or ('mps' if torch.backends.mps.is_available() else 'cpu'))


@torch.no_grad()
def network_luma(net, frames):
    """Deblurred luma of BGR uint8 frames, float 0..255. The network works on luma only."""
    y = np.stack(frames).astype('f')@LUMA
    x = torch.from_numpy(y).to(next(net.parameters()).device)[None, :, None].expand(-1, -1, 3, -1, -1)
    out = net(x/510+.25)[0].float().mean(1).sub(.25).mul(510).clamp(0, 255).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError('deblurring produced invalid values')
    return y, out


def shots(images):
    """Yield (cut before this frame, frame, luma)."""
    last = None
    for image in images:
        y = gray(image)
        yield last is not None and np.abs(y-last).mean() > CUT, image, y
        last = y


def deblur(images, net, size=12, margin=3, least=.02):
    """Yield every BGR frame, corrected where `exposure_map` finds exposure blur.

    Chunks overlap by `margin` frames that are computed twice and shown once. A chunk that
    is sharp is passed through unchanged without running the network.
    """
    window, done = deque(), 0

    def emit(final):
        frames, parts = [a for a, _ in window], [t for _, t in window]
        end = len(frames) if final else len(frames)-margin
        masks = [exposure_map(parts[max(0, i-margin):i+margin+1]) for i in range(done, end)]
        if max(m.mean() for m in masks) < least:
            yield from frames[done:end]
            return
        y, new = network_luma(net, frames)
        for i, m in zip(range(done, end), masks):
            change = m*(new[i]-y[i])
            yield np.clip(np.rint(frames[i]+change[..., None]), 0, 255).astype('uint8')

    for cut, image, y in shots(images):
        if cut and len(window) > done:
            yield from emit(True)
        if cut:
            window.clear()
            done = 0
        window.append((image, tensors(y)))
        if len(window) == done+size+margin:
            yield from emit(False)
            while len(window) > 2*margin:
                window.popleft()
            done = len(window)-margin
    if len(window) > done:
        yield from emit(True)


def steady(images):
    """Average each frame with its two neighbors along the motion where they agree.

    Codex's stabilizer for whole shots, rewritten for a stream. It is not recursive, so
    errors cannot build up, and frames across a cut are never mixed.
    """
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)

    def view(image):
        y = gray(image)
        # Registration at 720p is enough and keeps large outputs affordable.
        s = min(1, 720/min(y.shape))
        return image, y, cv.resize(y, None, fx=s, fy=s, interpolation=cv.INTER_AREA).astype('uint8')

    def mixed(center, near):
        image, y, guide = center
        top, mass = np.zeros_like(y), np.ones_like(y)
        for _, other, guide2 in near:
            if cv.absdiff(guide, guide2).mean() > 18:
                continue
            f = flow.calc(guide, guide2, None)
            ratio = np.array(y.shape[::-1], 'f')/guide.shape[::-1]
            f = cv.resize(f, y.shape[::-1], interpolation=cv.INTER_LINEAR)*ratio if f.shape[:2] != y.shape else f
            p = (grid(y.shape)+f).astype('f')
            d = cv.remap(other, p, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)-y
            inside = ((p >= 0) & (p <= np.array(y.shape[::-1])-1)).all(2)
            weight = inside*np.exp(-cv.GaussianBlur(d*d, (0, 0), 1.5)/64)
            top, mass = top+weight*d, mass+weight
        return np.clip(np.rint(image+(top/mass)[..., None]), 0, 255).astype('uint8')

    before = center = None
    for image in images:
        after = view(image)
        if center is not None:
            yield mixed(center, [a for a in (before, after) if a is not None])
        before, center = center, after
    if center is not None:
        yield mixed(center, [before] if before is not None else [])


def crisp(images, amount):
    """Give back the fine contrast that averaging took, 0.15 restores the level before V3."""
    for image in images:
        y = gray(image)
        change = amount*(y-cv.GaussianBlur(y, (0, 0), 2))
        yield np.clip(np.rint(image+change[..., None]), 0, 255).astype('uint8')


def maximum_v31(images, net=None, detail=0, **options):
    """Deblur blurred regions, run the current pipeline, then the evidence stage."""
    from hizli.maximum import maximum
    net = net or load_network()
    if net is None:
        warnings.warn('CLARITY_DEBLUR is not set, blurred regions stay as in V3', stacklevel=2)
    else:
        images = deblur(images, net)
    left, right = tee(images)
    out = steady(refine(left, maximum(right, local_peak=True), **options))
    return crisp(out, detail) if detail else out


if __name__ == '__main__':
    import argparse
    from hizli.animation import export
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--detail', type=float, default=0, help='0.15 keeps the texture level of the input')
    parser.add_argument('--quick', action='store_true', help='three solver steps instead of five')
    args = parser.parse_args()
    export(args.source, args.target, args.height, renderer=partial(
        maximum_v31, detail=args.detail, solver=QUICK if args.quick else FULL))
