"""Clean and simulated exposure evaluation, one clip per validation source."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from hizli.direct_render import load_direct, render
from hizli.maximum import maximum
from hizli.evaluate_texture import corr
from hizli.metrics import ssim_y, doku
from hizli.temporal_metrics import titreme, gecerli_ciftler
from hizli.train_anim2 import exposure


def measure(frames, targets, valid):
    def band(img):
        y = cv.cvtColor(img,cv.COLOR_RGB2GRAY).astype('f')
        return y-cv.GaussianBlur(y,(0,0),1.5)
    return [float(np.mean([ssim_y(a,b) for a,b in zip(frames,targets,strict=True)])),
            float(np.mean([np.abs(band(a)-band(b)).mean() for a,b in zip(frames,targets)])),
            float(titreme(frames,valid)) if sum(valid) else None,
            float(np.mean([doku(a) for a in frames])),
            float(np.mean([corr(a[:,:,::-1],b[:,:,::-1]) for a,b in zip(frames,targets)]))]


def evaluate(folder, models, simulate, count):
    low,hr = [np.load(folder/(part+'.npy'),mmap_mode='r')[:count] for part in ('lr','hr')]
    if simulate:
        low = [exposure(a,6,3,.65) for a in low]
    valid = gecerli_ciftler(low)
    def run(fn):
        images = (cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in low)
        result = [cv.cvtColor(cv.resize(frame,hr.shape[2:0:-1],interpolation=cv.INTER_AREA),
                              cv.COLOR_BGR2RGB) for frame in fn(images)]
        return result
    base = run(maximum)
    scores = [measure(base,hr,valid)]
    for model in models:
        candidate = run(lambda frames:render(frames,model))
        scores.append(measure(candidate,hr,valid))
    # Compare the last candidate to a control with matching high frequency energy.
    lo,hi = -.95,2.
    soft = [cv.GaussianBlur(a,(0,0),2) for a in base]
    for _ in range(10):
        gain = (lo+hi)/2
        control = [cv.addWeighted(a,1+gain,b,-gain,0) for a,b in zip(base,soft)]
        if np.mean([doku(a) for a in control]) < scores[-1][3]:
            lo = gain
        else:
            hi = gain
    scores.append(measure(control,hr,valid))
    print('RESULT',folder.name,json.dumps(scores),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models',type=Path,nargs='+')
    parser.add_argument('--roots',type=Path,nargs='+',required=True)
    parser.add_argument('--simulate',action='store_true')
    parser.add_argument('--count',type=int,default=20)
    args = parser.parse_args()
    cv.setNumThreads(2)
    nets = [load_direct(p,'mps' if torch.backends.mps.is_available() else 'cpu') for p in args.models]
    seen = set()
    for root in args.roots:
        for folder in sorted((root/'dogrulama').glob('v*_000')):
            if folder.name in seen:
                continue
            seen.add(folder.name)
            evaluate(folder,nets,args.simulate,args.count)
