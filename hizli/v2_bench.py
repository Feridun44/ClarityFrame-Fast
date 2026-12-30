"""Frozen baseline cache. Source identity, not frame, defines each split."""
from pathlib import Path
import argparse
import time
import numpy as np
import cv2 as cv
from hizli.maximum import maximum
from hizli.train_anim2 import exposure

TEST = (5,6,15,20,25,30)


def clip(k, n=12, split='dogrulama'):
    p = Path('veri','klip' if k < 25 else 'klip-4k',split,f'v{k:02}_000')
    lo, hi = (np.load(p/(name+'.npy'), mmap_mode='r')[:n] for name in ('lr','hr'))
    return np.ascontiguousarray(lo[...,::-1]), np.ascontiguousarray(hi[...,::-1])


def cache(root):
    for k in TEST:
        low, high = clip(k)
        for kind in ('clean','blur'):
            dst = root/f'{k}-{kind}.npz'
            if dst.exists():
                continue
            a = low if kind=='clean' else np.stack([exposure(x,6,3,.65) for x in low])
            start = time.perf_counter()
            b = np.stack([cv.resize(x,high.shape[2:0:-1],interpolation=cv.INTER_AREA)
                          for x in maximum(iter(a),local_peak=True)])
            assert b.shape == high.shape
            seconds = time.perf_counter()-start
            print(dst, seconds,flush=True)
            with dst.open('xb') as file:
                np.savez(file,low=a,high=high,base=b,seconds=seconds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    cv.setNumThreads(2)
    cache(parser.parse_args().root)
