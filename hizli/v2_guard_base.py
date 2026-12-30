"""Recreate the unmodified Maximum baseline omitted from the moving mask archive."""
import numpy as np
import cv2 as cv
from hizli.v2_guard_data import ROOT, OLD, TEST
from hizli.maximum import maximum


def prepare():
    cv.setNumThreads(1)
    for k in TEST:
        dest = ROOT/f'base{k}.npy'
        if dest.exists():
            continue
        low = np.load(OLD/f'{k}-mixed.npz')['low']
        base = np.stack([cv.resize(x,(384,384),interpolation=cv.INTER_AREA)
                         for x in maximum(iter(low),local_peak=True)])
        np.save(dest,base)


if __name__=='__main__':
    prepare()
