"""Estimate bounded inverse-exposure gains from aligned motion patches."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def basis(y, flow, grid):
    speed = cv.magnitude(*cv.split(flow))
    offset = flow * np.minimum(.24, 7.2 / (speed + .001))[..., None]
    smear = .2 * y
    for t in (-1., -.5, .5, 1.):
        smear += .2 * cv.remap(y, grid + t * offset, None, cv.INTER_LINEAR,
                                borderMode=cv.BORDER_REPLICATE)
    band = y - cv.GaussianBlur(y, (0, 0), 1.2)
    return speed, (y - smear) / (1 + (band / 20)**2)


def motion_gate(speed):
    # Do not extrapolate an exposure correction to very fast, ambiguous matches.
    return np.clip((speed-2)/6, 0, 1) * np.clip((32-speed)/8, 0, 1)


def patches(root, prefix):
    grid = np.stack(np.indices((80,80),dtype=np.float32)[::-1],axis=-1)
    for path in sorted(root.glob(prefix+'-*.npy')):
        for patch in np.load(path, mmap_mode='r'):
            y, _, _, vx, vy, target = patch.astype(np.float32)
            speed, x = basis(y*128, cv.merge((vx*24, vy*24)), grid)
            crop = np.s_[8:-8:2,8:-8:2]
            yield speed[crop], x[crop], (target-y)[crop]*128


def fit(root):
    # Robust slope per speed interval. Exclude near-static regions.
    edges = np.array([2, 6, 12, 18, 40])
    xy, xx = np.zeros(4), np.zeros(4)
    count = 0
    for speed, x, target in patches(root, 'aug18'):
        count += 1
        bins = np.searchsorted(edges, speed).ravel()
        robust = np.minimum(1., 15/(np.abs(target)+.01))
        xy += np.bincount(bins, (robust*x*target).ravel(), minlength=6)[1:5]
        xx += np.bincount(bins, (robust*x*x).ravel(), minlength=6)[1:5]
    if not np.all(xx > 0):
        raise ValueError('Missing motion training data')
    gains = np.clip(xy/xx, 0, 2).round(4)
    knots = (edges[1:]+edges[:-1]) / 2
    print('train', count, 'gains', gains, flush=True)
    totals = np.zeros(3)
    count = 0
    for speed, x, target in patches(root, 'val'):
        count += 1
        delta = np.clip(np.interp(speed, knots, gains)*x, -10, 10)*motion_gate(speed)
        mask = speed > 5
        totals += [(target[mask]**2).sum(), ((target-delta)[mask]**2).sum(), mask.sum()]
    if totals[2] == 0 or totals[1] >= totals[0]:
        raise ValueError('Validation failed')
    print('val', count, 'moving MSE', totals[:2]/totals[2])
    return dict(speed=knots.tolist(), gain=gains.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    result = fit(args.root)
    with args.out.open('x') as f:
        print(json.dumps(result), file=f)
