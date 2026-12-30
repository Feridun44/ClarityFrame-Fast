"""Offline paired measurement. Supply one uncut shot at a time."""
from pathlib import Path
import json
import argparse
import cv2 as cv
import numpy as np
from .perceptual_review import frames, common_motion, scores


def drift(a, b, ra, rb, pos, valid, tile=64):
    """Compare change of bandpass structure with actual change along reference flow."""
    def band(x):
        return cv.GaussianBlur(x.astype('f'), (0, 0), 1.2) - cv.GaussianBlur(x.astype('f'), (0, 0), 5)
    def delta(x, y):
        return band(x) - cv.remap(band(y), pos, None, cv.INTER_LINEAR)
    err = np.abs(delta(a, b) - delta(ra, rb))
    h, w = err.shape
    def blocks(x):
        return x[:h//tile*tile, :w//tile*tile].reshape(h//tile, tile, w//tile, tile).sum((1, 3))
    count = blocks(valid)
    keep = count >= tile**2 * .6
    if not keep.any():
        return None
    values = blocks(err * valid) / np.maximum(count, 1)
    y, x = np.unravel_index(np.argmax(np.where(keep, values, -1)), values.shape)
    return dict(mean=float(values[keep].mean()), p95=float(np.percentile(values[keep], 95)),
                peak=float(values[y, x]), xy=[int(x*tile), int(y*tile)], tiles=int(keep.sum()))


def measure(reference, offset, n, first, candidates):
    if not 0 <= first < n or offset < 0:
        raise ValueError('Invalid shot range')
    streams = [frames(reference, offset, n)] + [frames(f, s, n) for f, s in candidates.values()]
    rows, pairs, prev = [], [], None
    for i, images in enumerate(zip(*streams, strict=True)):
        anchor = i >= first and (i-first) % 16 == 0
        if i % 6 and not anchor:
            continue
        ref, *outs = [cv.cvtColor(a, cv.COLOR_BGR2GRAY) for a in images]
        if i % 6 == 0:
            rows.append([i+offset, {k: [v if np.isfinite(v) else None for v in scores(a, ref)]
                                    for k, a in zip(candidates, outs)}])
        if anchor:
            if prev is not None:
                r, old = prev
                pos, ok = common_motion(r, ref)
                ok &= np.abs(r.astype('f')-cv.remap(ref, pos, None, cv.INTER_LINEAR)) < 24
                pairs.append([i+offset-16, i+offset, float(ok.mean()),
                              {k: drift(a, b, r, ref, pos, ok)
                               for k, a, b in zip(candidates, old, outs)}])
            prev = ref, outs
    return dict(samples=rows, pairs=pairs)


if __name__ == '__main__':
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ref')
    p.add_argument('output', type=Path)
    p.add_argument('--shot', nargs=3, type=int, required=True, metavar=('OFFSET','N','FIRST'))
    p.add_argument('--candidate', nargs=3, action='append', required=True, metavar=('LABEL','PATH','OFFSET'))
    args = p.parse_args()
    files = {k: (f, int(s)) for k, f, s in args.candidate}
    result = measure(args.ref, *args.shot, files)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2))
