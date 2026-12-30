"""One-factor experiments on a frozen baseline and disjoint source IDs."""
from pathlib import Path
import argparse
import json
import time
import resource
import numpy as np
import cv2 as cv
import torch
from hizli.v2 import (planes, gray, fuse, channels, window, Memory, temporal,
                      refs_for, band, warp, grid)
from hizli.v2_bench import clip
from hizli.metrics import ssim_y
from hizli.temporal_metrics import gecerli_ciftler, titreme
from hizli.evaluate_texture import corr

MODES = 'ABCDEFGHIJKLT'


def fit():
    xx = np.eye(5)*100
    xy = np.zeros(5)
    for k in (1,2,3,4,8,9,10,11,12,13,14,16):
        low,hr = clip(k,12,'egitim')
        q = list(map(gray,low))
        for i in (2,5,8):
            base = cv.resize(q[i],hr.shape[2:0:-1],interpolation=cv.INTER_CUBIC)
            info,d,*_ = planes(q[i],list(refs_for(q,i,2)))
            features = channels(q[i],base,info,d).reshape(-1,5)[::9].astype('d')
            target = (gray(hr[i])-base).ravel()[::9]
            xx += features.T@features
            xy += features.T@target
    return np.linalg.solve(xx,xy).astype('f')


def metrics(out,hr,low):
    rgb = [a[:,:,::-1].copy() for a in out]
    valid = gecerli_ciftler([a[:,:,::-1].copy() for a in low])
    vals = []
    errors = []
    for a,b in zip(out,hr):
        x,y = gray(a),gray(b)
        errors.append(x-y)
        def grad(f):
            return cv.magnitude(cv.Sobel(f,5,1,0),cv.Sobel(f,5,0,1))
        gx,gy = grad(x),grad(y)
        dt = cv.distanceTransform((gy<70).astype('uint8'),cv.DIST_L2,3)
        ssim = [ssim_y(cv.resize(a[:,:,::-1],(s,s)),cv.resize(b[:,:,::-1],(s,s))) for s in (384,192,96)]
        vals.append([cv.PSNR(a,b),ssim[0],np.prod(np.maximum(ssim,0))**(1/3),
                     np.abs(band(x)-band(y)).mean(),corr(a,b),np.abs(gx-gy).mean(),
                     np.abs(np.abs(np.fft.rfft2(x))-np.abs(np.fft.rfft2(y))).mean()/len(y),
                     np.minimum(dt[gx>70],10).mean() if (gx>70).any() else 0])
    flick,warp_err = [],[]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    for i,ok in enumerate(valid,1):
        if not ok:
            continue
        f = dis.calc(*[gray(x).astype('uint8') for x in hr[i-1:i+1]],None)
        pos = grid(f.shape[:2])+f
        flick.append(np.abs(warp(errors[i],pos)-errors[i-1]).mean())
        warp_err.append(np.abs(warp(gray(out[i]),pos)-gray(out[i-1])).mean())
    result = dict(zip(('psnr','ssim','scale_ssim','detail','corr','gradient','frequency','edge'),
                      map(float,np.mean(vals,0))))
    result.update(jitter=float(titreme(rgb,valid)) if sum(valid) else None,
                  flicker=float(np.mean(flick)) if flick else None,
                  warp=float(np.mean(warp_err)) if flick else None)
    return result


def evaluate(path,coef):
    data = np.load(path)
    low,hr,base = (data[k] for k in ('low','high','base'))
    q = list(map(gray,low))
    out = {m:[] for m in MODES}
    memory = Memory()
    last = None
    start = time.monotonic()
    for i,y in enumerate(q):
        if last is not None and np.abs(y-last).mean()>36:
            memory = Memory()
            last = None
        r = window(y,last)//2
        refs = list(refs_for(q,i,r))
        extra = list(memory.retrieve(i,y,r))
        b = base[i]
        aligned = planes(y,refs)
        integer = planes(y,refs,subpixel=False)
        attentive = planes(y,refs,attention=True)
        long = planes(y,refs+extra) if extra else aligned
        for mode in MODES:
            args = integer if mode=='C' else attentive if mode=='H' else long if mode=='J' else aligned
            if mode=='L':
                args = planes(y,refs+extra,attention=True) if extra else attentive
            image = fuse(b,y,*args,mode,coef)
            if mode in ('T','L') and last is not None:
                image = temporal(image,out[mode][-1],y,last)
            out[mode].append(image)
        if i==len(q)//2:
            np.savez(path.with_suffix('.maps'),**aligned[0])
        memory.add(i,y)
        last = y
    record = {'baseline_s':float(data['seconds']),'all_modes_s':time.monotonic()-start,
              'rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    for mode in MODES:
        record[mode] = metrics(out[mode],hr,low)
    np.savez(path.with_suffix('.render'),**{m:np.stack(out[m]) for m in 'DLT'})
    path.with_suffix('.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(path.stem,record['A']['ssim'],record['L']['ssim'],record['all_modes_s'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    root = parser.parse_args().root
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    coeff = fit()
    print('ridge',coeff,flush=True)
    np.save(root/'coeff.npy',coeff)
    for f in sorted(root.glob('*-*.npz')):
        if f.stem.endswith(('-clean','-blur')):
            evaluate(f,coeff)
