"""A cleaner Maximum Quality: the plain Natural model, multi-frame evidence, bounded contrast.

The stages of `maximum` that sharpen before and after the model, and its choice between two
models, lowered the similarity to the real video in every ablation. Here nothing touches the
input. Contrast is added once, at the end.
"""
from itertools import groupby, tee

from engine import FAST_MODEL
from hizli.infer import yukle
from hizli.maximum import natural, scenes
from hizli.v3 import refine
from hizli.v31 import crisp, steady

# Chosen on 23 tuning clips, see docs/dengeli-kalite.md.
CONTRAST = .45
FAST_CONTRAST = .3


def upscale(images):
    """Natural model at four times the input, with its memory cleared at every cut."""
    net, dtype = yukle(FAST_MODEL, 'mps')
    for _, group in groupby(scenes(images), key=lambda item: item[0]):
        yield from natural(net, dtype, (image for _, image in group))


def faithful(images, *, fast=False, contrast=None):
    """Yield BGR uint8 frames at four times the input. `fast` skips the multi-frame stage."""
    if contrast is None:
        contrast = FAST_CONTRAST if fast else CONTRAST
    if fast:
        frames = upscale(images)
    else:
        left, right = tee(images)
        frames = refine(left, upscale(right))
    yield from crisp(steady(frames), contrast)


if __name__ == '__main__':
    import argparse
    from functools import partial
    from pathlib import Path
    from hizli.animation import export
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--fast', action='store_true', help='skip the multi-frame stage')
    args = parser.parse_args()
    export(args.source, args.target, args.height, renderer=partial(faithful, fast=args.fast))
