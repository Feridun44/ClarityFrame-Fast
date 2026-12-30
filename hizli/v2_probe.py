"""Synthetic motion known before downsampling, plus independent operating sweeps."""
import json
import sys
from pathlib import Path
import numpy as np
import cv2 as cv
from hizli.v2 import grid, register, dense, gray, planes, refs_for, maps, warp
from hizli.v2_geometry import reconstruct
from hizli.v2_bench import clip


def patterns():
    yy,xx=np.indices((384,384),dtype='f')-192
    return dict(edge=(xx>yy*.23).astype('f')*180+35,
                star=127+95*np.sign(np.sin(37*np.arctan2(yy,xx))),
                zone=127+95*np.sin((xx**2+yy**2)*.007),
                lines=127+95*np.sin(xx*1.25+yy*.23))


def observe(hr, shift, noise=0, rng=None):
    x,y=shift
    mat=np.float32([[1,0,x*3],[0,1,y*3]])
    moved=cv.warpAffine(hr,mat,hr.shape[::-1],flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT)
    a=cv.resize(moved,(128,128),interpolation=cv.INTER_AREA)
    if noise:
        a+=rng.normal(0,noise,a.shape)
    return np.clip(a,0,255).astype('f')


def accuracy():
    rng=np.random.default_rng(17)
    errors={}
    for noise in (0,3):
        for k in (1,2,3,4,8,9):
            hr=gray(clip(k,1,'egitim')[1][0])
            a=observe(hr,(0,0),noise,rng)
            for xy in rng.uniform(-.9,.9,(6,2)):
                b=observe(hr,xy,noise,rng)
                for method in ('phase','lk','ecc'):
                    m=register(a.copy(),b.copy(),method)
                    if m is None:
                        continue
                    d=dense(m,a.shape)[16:-16,16:-16]
                    for q in (1,2,4,8,16,0):
                        e=d if q==0 else np.rint(d*q)/q
                        errors.setdefault(f'{noise}-{method}-{q}',[]).append(float(np.linalg.norm(e-xy,axis=2).mean()))
    return {k:[len(v),np.mean(v),np.percentile(v,95)] for k,v in errors.items()}


def charts(root):
    result={}
    for key,hr in patterns().items():
        offsets=[(x/3,y/3) for y in (0,1,-1) for x in (0,1,-1)]
        obs=[observe(hr,p) for p in offsets]
        flows=[np.broadcast_to(-np.float32(p),(128,128,2)) for p in offsets]
        start=cv.resize(obs[0],(384,384),interpolation=cv.INTER_CUBIC)
        outputs=[start]
        for steps in (1,5,15):
            outputs.append(reconstruct(start,obs,flows,steps=steps,prior=.02))
        result[key]=[cv.PSNR(a[14:-14,14:-14],hr[14:-14,14:-14]) for a in outputs]
        cv.imwrite(str(root/(key+'.png')),np.clip(np.hstack(outputs+[hr]),0,255).astype('uint8'))
    return result


def sweep():
    rows=[]
    for k in (17,18):
        y=gray(clip(k,1,'egitim')[1][0])
        rng=np.random.default_rng(k)
        frames=[observe(y,p,1,rng) for p in rng.uniform(-.85,.85,(49,2))]
        frames[24]=cv.GaussianBlur(observe(y,(0,0)),(0,0),.85)
        target=observe(y,(0,0))
        for n in (3,5,7,11,15,25,49):
            for top in (1,2,3,5):
                mm,d,*_=planes(frames[24],list(refs_for(frames,24,n//2)),top=top)
                rows.append([k,n,top,float(mm['count'].mean()),cv.PSNR(frames[24]+d,target)])
        for scale in (8,16,32,64,128):
            mm,d,*_=planes(frames[24],list(refs_for(frames,24,3)),scales=(scale,))
            rows.append([k,0,scale,float(mm['count'].mean()),cv.PSNR(frames[24]+d,target)])
    return rows


if __name__=='__main__':
    cv.setNumThreads(1)
    root=Path(sys.argv[1])
    for name,fn in [('epe',accuracy),('charts',lambda:charts(root)),('sweep',sweep)]:
        result=fn()
        (root/(name+'.json')).write_text(json.dumps(result,indent=2))
        print(name,str(result)[:240],flush=True)
