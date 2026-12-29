"""Fit two detail gains to clean targets with and without simulated exposure."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.peak import sample, signals, band
from hizli.train_texture import sources
from hizli.train_anim2 import exposure


def fit(roots):
    paths = sources(roots)['egitim']
    gram = np.eye(2)*1000
    rhs = np.zeros(2)
    for n, path in enumerate(paths):
        low, high = [np.load(path/name, mmap_mode='r') for name in ('lr.npy','hr.npy')]
        i = len(low)//2
        frames = [sample(cv.cvtColor(a,cv.COLOR_RGB2BGR)) for a in low[max(0,i-12):i+13]]
        k = min(12,i)
        clean = cv.resize(cv.cvtColor(high[i],cv.COLOR_RGB2GRAY),low.shape[2:0:-1],
                          interpolation=cv.INTER_AREA).astype('f')
        for blur in (False, True):
            if blur:
                frames[k] = sample(exposure(frames[k][0], 5, (n%7)-3, .65))
            x = np.stack(signals(frames,k),-1).reshape(-1,2).astype('d')
            target = band(clean-frames[k][1]).ravel()
            gram += x.T @ x
            rhs += x.T @ target
        if n%100 == 0:
            print(n, np.linalg.solve(gram,rhs),flush=True)
    # Solve the box-constrained least squares problem on the interior and edges.
    candidates = [np.linalg.solve(gram,rhs).clip(0,1)]
    for j in (0,1):
        for limit in (0,1):
            v = np.zeros(2)
            v[j] = limit
            v[1-j] = np.clip((rhs[1-j]-gram[1-j,j]*limit)/gram[1-j,1-j],0,1)
            candidates.append(v)
    best = min(candidates,key=lambda v:v@gram@v-2*v@rhs)
    return dict(weights=best.tolist(),clips=len(paths))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('roots',type=Path,nargs='+')
    args = p.parse_args()
    cv.setNumThreads(1)
    result = fit(args.roots)
    print(result)
    with args.out.open('x') as fp:
        fp.write(json.dumps(result)+'\n')
