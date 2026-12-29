"""Conservative local shutter detector. Apply after every temporal correction."""
import cv2 as cv
import numpy as np
import torch
from torch import nn
from hizli.v2 import gray, blur
from hizli.v2_exposure import shutter
from hizli.v2_guard_data import ROOT, SOURCES


def describe(y):
    # Normalize contrast locally so that flat shadows are not a blur label.
    x = y-blur(y,1.5)
    s = np.sqrt(blur(x*x,3)+1)
    return np.stack([x/s,(y-blur(y,.65))/s,np.log(s)/3]).astype('f')


def detector():
    return nn.Sequential(nn.PixelUnshuffle(2),nn.Conv2d(12,24,3,padding=1),nn.ReLU(),
                         nn.Conv2d(24,24,3,stride=2,padding=1),nn.ReLU(),
                         nn.Conv2d(24,32,3,padding=1),nn.ReLU(),
                         nn.Conv2d(32,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))


def examples():
    rng = np.random.default_rng(171)
    xx,yy = [],[]
    r,c = np.indices((128,128))
    for k in SOURCES:
        for frame in np.load(ROOT/f'train{k}.npy'):
            y = gray(frame)
            for j in range(6):
                t = rng.uniform(0,np.pi)
                v = rng.uniform(2.7,6)*np.array([np.cos(t),np.sin(t)])
                dist = np.hypot((r-rng.uniform(20,108))*rng.uniform(.6,1.5),c-rng.uniform(20,108))
                mask = np.clip((rng.uniform(25,64)-dist)/4,0,1)
                if j==0:
                    mask.fill(0)
                if j==1:
                    mask.fill(1)
                if j==2:
                    mask = 1-mask
                b = cv.filter2D(y,-1,shutter(*v))
                a = y+(b-y)*mask
                if j==0:
                    a = blur(y,rng.uniform(.15,.75))
                a = np.clip(np.rint(a+rng.normal(0,rng.uniform(0,.5),y.shape)),0,255).astype('f')
                xx.append(describe(a))
                yy.append(cv.resize(mask.astype('f'),(32,32),interpolation=cv.INTER_AREA))
    return torch.from_numpy(np.stack(xx)),torch.from_numpy(np.stack(yy))[:,None]


def train():
    cv.setNumThreads(1)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    x,y = examples()
    net = detector().to(memory_format=torch.channels_last)
    x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(16):
        total = 0
        for idx in torch.randperm(len(y)).split(24):
            logits = net(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits,y[idx],weight=2-y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        print(epoch,round(total/len(y),5),flush=True)
    torch.save(net.state_dict(),ROOT/'protect.pt')


if __name__=='__main__':
    train()


def load():
    model = detector()
    model.load_state_dict(torch.load(ROOT/'protect.pt',weights_only=True,map_location='cpu'))
    return model.eval()


@torch.no_grad()
def confidence(low,net):
    """One likelihood per input pixel. Accept BGR or luminance."""
    features = np.stack([describe(gray(a) if a.ndim==3 else a.astype('f')) for a in low])
    p = torch.sigmoid(net(torch.from_numpy(features)))[:,0].numpy()
    return np.stack([cv.resize(a,low.shape[2:0:-1]) for a in p])


def alpha(prob,shape):
    out = []
    for a in prob:
        # A safety margin belongs inside the support, never blur across its edge.
        inner = cv.erode((a>.75).astype('uint8'),np.ones((7,7),'uint8'))
        dist = cv.distanceTransform(inner,cv.DIST_L2,3)
        m = np.minimum(np.clip((a-.75)*5,0,1),np.minimum(dist/4,1))
        out.append(cv.resize(m,shape[::-1])*cv.resize(inner,shape[::-1],interpolation=cv.INTER_NEAREST))
    return np.stack(out).astype('f')


def protect(base,candidate,mask):
    if base.shape!=candidate.shape or base.shape[:3]!=mask.shape or not np.isfinite(mask).all():
        raise ValueError('unaligned or invalid gate')
    mix = np.clip(mask,0,1)
    if base.ndim==4:
        mix = mix[...,None]
    out = np.clip(np.rint(base+mix*(candidate.astype('f')-base)),0,255).astype('uint8')
    return np.where(mix>0,out,base)


def matched(base,candidate):
    """Claude's equal-texture control. Match luminance high-pass RMS per frame."""
    result = []
    for a,b in zip(base,candidate,strict=True):
        x,y = (gray(v) if v.ndim==3 else v.astype('f') for v in (a,b))
        h = x-blur(x,2)
        hh = h-blur(h,2)
        target = (y-blur(y,2)).std()
        lo,hi = -1.,6.
        for _ in range(12):
            mid = (lo+hi)/2
            if (h+mid*hh).std()<target:
                lo = mid
            else:
                hi = mid
        d = mid*h
        result.append(np.clip(np.rint(a+(d[...,None] if a.ndim==3 else d)),0,255).astype('uint8'))
    return np.stack(result)


def guarded_mask(low,base,candidate,prob,ids):
    """Reject uncertain broad corrections, especially on naturally soft scenes."""
    if ids.shape != (len(low),7,7) or prob.shape != low.shape[:3]:
        raise ValueError('unaligned direction grid')
    support = (ids>0)*np.exp(2j*np.pi*ids/18)
    gate = alpha(prob,base.shape[1:3])
    # A short-lived alignment of camera motion must not unlock a full shot.
    consistent = abs(support.mean())>.65
    for i,(a,b,c) in enumerate(zip(low,base,candidate,strict=True)):
        coherent = abs(support[i].mean())
        if consistent and coherent>.55 and prob[i].mean()>.65:
            # A pervasive shutter still cannot overrule confident negative labels.
            gate[i] = cv.resize(np.clip((prob[i]-.4)*4,0,1),gate.shape[2:0:-1])
            gate[i] *= cv.resize((prob[i]>.4).astype('f'),gate.shape[2:0:-1],interpolation=cv.INTER_NEAREST)
        else:
            votes = cv.resize(np.abs(support[i]).astype('f'),a.shape[1::-1])
            reliable = np.clip((votes-.2)*2,0,1)
            if prob[i].mean()>.65:
                def discrepancy(frame):
                    pred = cv.resize(frame,a.shape[1::-1],interpolation=cv.INTER_AREA)
                    return cv.absdiff(pred,a).mean(2).astype('f')
                gain = discrepancy(b)-discrepancy(c)
                if gain.mean()<=0:
                    gate[i] = 0
                    continue
                reliable *= np.clip(blur(gain,5),0,1)
            gate[i] *= cv.resize(reliable,gate.shape[2:0:-1])
    return gate
