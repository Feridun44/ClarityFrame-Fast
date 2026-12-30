"""Offline evaluation only. All comparison streams must be synchronized CFR 30, 1080x1920."""
import argparse
import json
import random
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from .metrics import _detay

def ssim(a,b):
    def avg(x):
        return cv.GaussianBlur(x, (11,11), 1.5)
    x,y = a.astype('f'), b.astype('f')
    u,v = avg(x), avg(y)
    return np.mean(((2*u*v+6.5025)/(u*u+v*v+6.5025)) *
                   ((2*(avg(x*y)-u*v)+58.5225)/(avg(x*x+y*y)-u*u-v*v+58.5225)))


def scores(y, ref):
    a,b = _detay(y),_detay(ref)
    a-=a.mean()
    b-=b.mean()
    energy=float(b.std())
    return [float(ssim(y,ref)),float(a.std())/energy if energy else np.nan,
            float((a*b).mean())/(energy*float(a.std())) if energy and a.std() else np.nan]


def common_motion(prev,y):
    h,w=y.shape
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    resize=lambda x: cv.resize(x,(w//2,h//2),interpolation=cv.INTER_AREA)
    a,b=resize(prev),resize(y)
    f=flow.calc(a,b,None)
    r=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(b,a,None)
    grid=np.indices(a.shape,dtype='f')[::-1].transpose(1,2,0)
    p=grid+f
    ok=(np.linalg.norm(f+cv.remap(r,p,None,cv.INTER_LINEAR),axis=2)<1)
    pos=cv.resize(f,(w,h))*2+np.indices((h,w),dtype='f')[::-1].transpose(1,2,0)
    valid=(cv.resize(ok.astype('uint8'),(w,h),interpolation=cv.INTER_NEAREST)>0)
    valid &= (pos[...,0]>=1)&(pos[...,0]<w-2)&(pos[...,1]>=1)&(pos[...,1]<h-2)
    return pos,valid


def difference(before,after,pos,valid):
    a=_detay(before)[valid]
    b=cv.remap(_detay(after),pos,None,cv.INTER_LINEAR)[valid]
    return np.array([np.abs(a-b).sum(dtype='d'),(np.abs(a)+np.abs(b)).sum(dtype='d')*.5])


def frames(path,start,n):
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    try:
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-30)>.01:
            raise ValueError(f'Expected 30 fps: {path}')
        if start and not cap.set(cv.CAP_PROP_POS_FRAMES,start):
            raise ValueError('Cannot seek')
        for i in range(n):
            ok,a=cap.read()
            if not ok or a.shape!=(1920,1080,3):
                raise ValueError(f'Invalid frame {i+start} in {path}')
            yield a
    finally:
        cap.release()


def run(files, reference, dest, n, roi, seed, controls=None):
    if n<2 or len(files)!=2 or 'reference' in files:
        raise ValueError('Compare two videos over at least two frames within one shot')
    x,y=roi
    if not (0<=x<=720 and 0<=y<=1440):
        raise ValueError('Outside frame')
    dest.mkdir(parents=True,exist_ok=False)
    order=list(files)
    random.Random(seed).shuffle(order)
    all_files = dict(files)
    for label, pair in (controls or {}).items():
        if label in all_files or label=='reference':
            raise ValueError('Duplicate label')
        all_files[label]=pair
    streams={name:frames(f,s,n) for name,(f,s) in dict(all_files,reference=reference).items()}
    stats={k:[] for k in streams}
    sums={k:np.zeros(2) for k in streams}
    prev=None
    valid_count=0
    cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-s','1440x740','-pix_fmt','bgr24','-r','30','-i','-',
         '-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','12','-pix_fmt','yuv420p',str(dest/'AB.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for i in range(n):
            images={k:next(s) for k,s in streams.items()}
            gray={k:cv.cvtColor(v,cv.COLOR_BGR2GRAY) for k,v in images.items()}
            target=gray['reference']
            if prev is not None:
                pos,valid=common_motion(prev['reference'],target)
                valid_count+=valid.mean()
            sheet=np.full((740,1440,3),19,np.uint8)
            for k,a in gray.items():
                stats[k].append(scores(a,target))
                if prev is not None:
                    sums[k]+=difference(prev[k],a,pos,valid)
            for j,k in enumerate(order):
                a=images[k]
                u=j*720
                cv.putText(sheet,'AB'[j],(u+12,30),cv.FONT_HERSHEY_SIMPLEX,.85,(235,235,235),2,cv.LINE_AA)
                sheet[66:706,u:u+360]=cv.resize(a,(360,640),interpolation=cv.INTER_AREA)
                sheet[146:626,u+360:u+720]=a[y:y+480,x:x+360]
            enc.stdin.write(sheet.tobytes())
            if i==n//2:
                cv.imwrite(str(dest/'AB.png'),sheet)
            prev=gray
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError('Video encode failed')
    result={'labels':dict(zip('AB',order)), 'n':n,'roi':roi,'seed':seed,'coverage':valid_count/(n-1)}
    for k,v in stats.items():
        diff,energy=sums[k]
        result[k]={}
        for metric, samples in zip(('ssim','texture','correlation'),zip(*v)):
            finite=[x for x in samples if np.isfinite(x)]
            result[k][metric]=float(np.mean(finite)) if finite else None
        result[k]['warp']=diff/energy if energy else None
    (dest/'key.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


if __name__=='__main__':
    cv.setNumThreads(1)
    p=argparse.ArgumentParser()
    for key in ['left','right','ref']:
        p.add_argument('--'+key,nargs=3,required=True,metavar=('NAME','PATH','START'))
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--roi',type=int,nargs=2,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    run({k:(f,int(i)) for k,f,i in [args.left,args.right]},(args.ref[1],int(args.ref[2])),args.dest,args.n,args.roi,args.seed)
