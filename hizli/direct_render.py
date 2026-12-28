"""Experimental direct renderer using the existing 4x export contract."""
from itertools import groupby
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from hizli.anim2 import features
from hizli.direct import Direct
from hizli.maximum import scenes, lock_detail
from hizli.texture import predict


def load_direct(path, device):
    model = Direct()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    return model.eval().to(device,memory_format=torch.channels_last)


def reconstruct(frames, model):
    stream = (cv.cvtColor(a,cv.COLOR_BGR2RGB) for a in frames)
    prev, center = None, next(stream,None)
    while center is not None:
        after = next(stream,None)
        # features masks unreliable neighbor samples and out-of-frame flow.
        y = predict(model,features(prev,center,after))
        color = cv.resize(cv.cvtColor(center,cv.COLOR_RGB2YCrCb),y.shape[::-1],
                          interpolation=cv.INTER_CUBIC)
        color[:,:,0] = np.clip(np.rint(y),0,255).astype(np.uint8)
        result = cv.cvtColor(color,cv.COLOR_YCrCb2BGR)
        yield cv.resize(result,None,fx=2,fy=2,interpolation=cv.INTER_LANCZOS4)
        prev, center = center, after


def render(images, model):
    for _, scene in groupby(scenes(images),key=lambda pair:pair[0]):
        yield from lock_detail(reconstruct((a for _,a in scene),model))


if __name__=='__main__':
    import argparse
    from hizli.animation import export
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('weights',type=Path)
    args = p.parse_args()
    model = load_direct(args.weights,'mps' if torch.backends.mps.is_available() else 'cpu')
    export(args.source,args.target,1080,renderer=lambda frames:render(frames,model))
