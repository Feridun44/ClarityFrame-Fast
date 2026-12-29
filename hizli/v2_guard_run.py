"""Opt-in V2 for a single uncut 12-frame crop, separate from application defaults."""
import sys
import cv2 as cv
import numpy as np
import torch
from hizli.v2_object import load as load_local, restore
from hizli.v2_guard import load, confidence, guarded_mask, protect


def run(low,base):
    if low.shape!=(12,128,128,3) or base.shape!=(12,384,384,3):
        raise ValueError('Expected synchronized 128px and 384px BGR crops')
    if low.dtype!=np.uint8 or base.dtype!=np.uint8:
        raise ValueError('Expected uint8 BGR')
    candidate,_,ids = restore(low,base,load_local())
    mask = guarded_mask(low,base,candidate,confidence(low,load()),ids)
    return protect(base,candidate,mask),mask


if __name__=='__main__':
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    with np.load(sys.argv[1]) as data:
        out,mask = run(data['low'],data['base'])
    with open(sys.argv[2],'xb') as f:
        np.savez(f,out=out,mask=mask)
