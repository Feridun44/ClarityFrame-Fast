"""CPU benchmark with a texture-matched sharpening control on held-out clips."""
from pathlib import Path
import argparse
import torch
import numpy as np
import cv2 as cv
from hizli.texture import load_texture,restore_texture
from hizli import maximum as m
from hizli.temporal_metrics import titreme,gecerli_ciftler
from hizli.metrics import ssim_y
from hizli.anim2 import restore
from hizli.infer import buyut
from hizli.temporal_clean import clean

def hf(a):
    y=cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')
    return y-cv.GaussianBlur(y,(0,0),2)
def corr(a,b):
    x,y=hf(a),hf(b)
    return np.mean(x*y)/(x.std()*y.std()+1e-8)
def evaluate(x,y,name,net,kind,candidate):
    net.gecmis=(None,None)
    valid=gecerli_ciftler([cv.cvtColor(a,cv.COLOR_BGR2RGB) for a in x])
    st=m.profile(x[:12]);st.update(contrast=1.,saturation=1.)
    rendered=[]
    prev=None
    for a in restore(clean(iter(x),st['noise']),m.AUTO_MODEL,'cpu'):
        low=m.enhance(a,prev,st);prev=a
        high=buyut(net,kind,cv.cvtColor(low,cv.COLOR_BGR2RGB),'cpu')
        rendered.append(m.finish(low,cv.resize(high[:,:,::-1],(low.shape[1]*4,low.shape[0]*4),interpolation=cv.INTER_LANCZOS4)))
    def output(frames):
        return [cv.resize(f,y[0].shape[1::-1],interpolation=cv.INTER_AREA) for f in m.lock_detail(frames)]
    old=output(rendered)
    new=output(restore_texture(x,rendered,candidate))
    def sharp(a,g):
        return cv.addWeighted(a,1+g,cv.GaussianBlur(a,(0,0),2),-g,0)
    goal=np.mean([hf(a).std() for a in new])
    lo,hi=-.5,1
    for _ in range(9):
        g=(lo+hi)/2
        if np.mean([hf(sharp(a,g)).std() for a in old])<goal:lo=g
        else:hi=g
    def assess(seq):
        return [np.mean([ssim_y(a[:,:,::-1],b[:,:,::-1]) for a,b in zip(seq,y)]),np.mean([hf(a).std()/max(hf(b).std(),1e-8) for a,b in zip(seq,y)]),titreme([a[:,:,::-1].copy() for a in seq],valid),np.mean([corr(a,b) for a,b in zip(seq,y)])]
    scores=np.asarray([assess(z) for z in [old,new,[sharp(a,g) for a in old]]])
    print(name, scores.tolist(),flush=True)
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('validation',type=Path)
    parser.add_argument('weights',type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    net,kind = m.yukle(m.FAST_MODEL,'cpu')
    candidate = load_texture(args.weights,'cpu')
    results = []
    for folder in sorted(args.validation.glob('v*_*')):
        if int(folder.name.split('_')[-1]) >= 3:
            continue
        x,y = [[cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in np.load(folder/(n+'.npy'),mmap_mode='r')[:12]]
               for n in ('lr','hr')]
        results.append(evaluate(x,y,folder.name,net,kind,candidate))
    if not results:
        parser.error('No validation clips found')
    print('rows: base, model, matched sharpness. Columns: SSIM, relative detail, flicker, correlation')
    print(np.nanmean(results,axis=0))
