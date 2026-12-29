"""Train local gains with clean, isolated, and multi-frame exposure examples."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.peak import sample, signals, band, bins
from hizli.train_texture import sources
from hizli.train_anim2 import exposure


def fit(roots, sustained=False):
    paths = sources(roots)['egitim']
    if sustained:
        # Keep the fourth comparison source out of fitting.
        paths = [p for p in paths if not p.name.startswith('v07_')]
    xx = np.full(64, 1000.)
    xy = .8*xx if sustained else np.zeros(64)
    for n,path in enumerate(paths):
        low,high = [np.load(path/name, mmap_mode='r') for name in ('lr.npy','hr.npy')]
        mid = len(low)//2
        original = [cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in low[max(0,mid-12):mid+13]]
        k = min(12,mid)
        clean = cv.resize(cv.cvtColor(high[mid],cv.COLOR_RGB2GRAY),low.shape[2:0:-1],
                          interpolation=cv.INTER_AREA).astype('f')
        for kind in range(4 if sustained else 3):
            frames = original.copy()
            if kind == 1:
                frames[k] = exposure(original[k],3+n%5,n%7-3,.65)
            if kind == 2 and 2 <= k < len(frames)-2:
                frames[k] = np.rint(np.mean(original[k-2:k+3],axis=0)).astype('uint8')
            if kind == 3:
                # Continuous exposure over five frames, with clean center targets.
                light = (np.asarray(original,dtype=np.float32)/255)**2.2
                frames = [np.rint(255*light[max(0,j-2):j+3].mean(0)**(1/2.2)).astype('uint8')
                          for j in range(len(original))]
            data = list(map(sample,frames))
            a,b = signals(data,k)
            delta = a+b
            index = bins(data[k][1],delta).ravel()
            # Penalize changes in clean clips, retain the clean reference for degraded ones.
            target = band(clean-data[k][1])
            energy = np.bincount(index,(delta*delta).ravel(),minlength=64)
            if sustained:
                # Penalize departure from the stable fixed-gain reference.
                xx += 2*energy
                xy += .8*energy
            else:
                xx += energy*(3 if kind==0 else 1)
            xy += np.bincount(index,(delta*target).ravel(),minlength=64)
        if n%100==0:
            print(n,flush=True)
    return dict(weights=(xy/xx).clip(0,1).round(6).tolist(),clips=len(paths))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--sustained',action='store_true')
    args = p.parse_args()
    cv.setNumThreads(1)
    result = fit(args.roots,args.sustained)
    with args.out.open('x') as fp:
        fp.write(json.dumps(result)+'\n')
