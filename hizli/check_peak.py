"""Isolate temporal recovery from sharpening on intermittent exposure blur."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from hizli.peak import learned, transfer
from hizli.train_anim2 import exposure
from hizli.metrics import ssim_y


def evaluate(folder, average=False):
    clip = np.load(folder/'lr.npy',mmap_mode='r')[:20]
    target = [cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in clip]
    blurred = [exposure(a,6,3,.65) if i%3==1 else a for i,a in enumerate(target)]
    if average:
        blurred = [np.rint(np.mean(target[max(i-2,0):i+3],0)).astype('uint8')
                   if i%3==1 else a for i,a in enumerate(target)]
    def score(seq):
        def avg(test):
            return float(np.mean([ssim_y(a[:,:,::-1].copy(),b[:,:,::-1].copy())
                                  for i,(a,b) in enumerate(zip(seq,target,strict=True))
                                  if (i%3==1)==test]))
        return avg(True), avg(False)
    return np.array([score(blurred),score(list(transfer(blurred,(.8,.8)))),
                     score(list(transfer(blurred,learned()))),
                     score(list(transfer(blurred,learned(True)))),
                     score(list(transfer(blurred,learned(motion=True))))])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('roots',type=Path,nargs='+')
    parser.add_argument('--average',action='store_true')
    args = parser.parse_args()
    cv.setNumThreads(1)
    results = {}
    for root in args.roots:
        for path in sorted((root/'dogrulama').glob('v*_000')):
            if path.name not in results:
                results[path.name] = evaluate(path,args.average)
                print(path.name,results[path.name].tolist(),flush=True)
    print('mean',np.mean(list(results.values()),0))
