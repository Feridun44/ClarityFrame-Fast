"""Reproduce the 14-frame compressed exposure comparison on local 60 fps clips."""
import argparse
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from engine import FAST_MODEL
from hizli import maximum as m
from hizli.degrade import _h264
from hizli.infer import yukle
from hizli.metrics import ssim_y, _detay
from hizli.peak import learned, transfer
from hizli.temporal_metrics import titreme


def pairs(path, start):
    cmd = ['ffmpeg','-nostdin','-v','error','-ss',str(start),'-i',str(path),
           '-frames:v','60','-vf',
           "scale='if(gt(iw,ih),-2,1080)':'if(gt(iw,ih),1080,-2)':flags=area,crop=960:960",
           '-pix_fmt','rgb24','-f','rawvideo','-']
    raw = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(60,960,960,3)
    centers = raw[2:58:4].copy()
    low = []
    for i in range(0,56,4):
        light = np.mean([(x/255.)**2.2 for x in raw[i:i+5]],0)
        image = np.rint(light**(1/2.2)*255).astype('uint8')
        low.append(cv.resize(image,(320,320),interpolation=cv.INTER_AREA))
    rate = round(.08*320*320*25)
    encoded = _h264(np.stack(low),'-profile:v','main','-b:v',rate,
                    '-maxrate',2*rate,'-bufsize',4*rate)
    return [cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in encoded], centers


def scores(frames, targets):
    def gray(image):
        return cv.cvtColor(image,cv.COLOR_RGB2GRAY)

    def small(image):
        return cv.resize(gray(image),(480,480),interpolation=cv.INTER_AREA)

    def texture(seq):
        return np.mean([_detay(gray(a)).std() for a in seq])

    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    truth = [small(a) for a in targets]
    err = [small(a).astype('f')-b for a,b in zip(frames,truth,strict=True)]
    grid = np.stack(np.indices((480,480),dtype='f')[::-1],-1)
    residual = []
    for i in range(1,len(err)):
        flow = dis.calc(truth[i],truth[i-1],None)
        prev = cv.remap(err[i-1],grid+flow,None,cv.INTER_LINEAR)
        residual.append(np.abs(err[i]-prev).mean())
    return (np.mean([ssim_y(a,b) for a,b in zip(frames[1:-1:3],targets[1:-1:3])]),
            texture(frames)/texture(targets),titreme(frames),np.mean(residual))


def evaluate(path,start,net,dtype):
    images,targets = pairs(path,start)
    settings = m.choose(images[:12],net,dtype)
    settings.update(contrast=1.,saturation=1.)
    results = []
    for weights in (None,(.8,.8),learned(True),learned(motion=True)):
        seq = iter(images) if weights is None else transfer(images,weights)
        restored = m.render_scene(m.corrected(seq,settings),settings['model'],net,dtype)
        frames = [cv.resize(a,(960,960),interpolation=cv.INTER_AREA)[:,:,::-1].copy()
                  for a in m.lock_detail(restored)]
        results.append(scores(frames,targets))
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip',nargs=2,action='append',required=True,metavar=('VIDEO','SECONDS'))
    args = parser.parse_args()
    cv.setNumThreads(2)
    model,kind = yukle(FAST_MODEL,'mps')
    rows = [evaluate(Path(p),float(t),model,kind) for p,t in args.clip]
    print('baseline, fixed, local, motion')
    print(np.mean(rows,axis=0))
