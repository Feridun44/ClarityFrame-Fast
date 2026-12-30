"""Local shutter classifier. Angle is axial, since either sign gives the same PSF."""
import cv2 as cv
import numpy as np
import torch
from torch import nn
from hizli.v2 import gray
from hizli.v2_bench import clip
from hizli.v2_exposure import shutter, TRAIN
from hizli.v2_real import ROOT

VECTORS = np.float32([[0,0]]+[[r*np.cos(a),r*np.sin(a)]
                      for r in (2.5,3.5,4.5,5.5) for a in np.arange(18)*np.pi/18])
TAPER = np.float32(np.outer(np.hanning(32),np.hanning(32)))
RADIUS = np.hypot(np.fft.fftfreq(32)[:,None],np.fft.rfftfreq(32)[None,:])
MASK = (RADIUS>.09)&(RADIUS<.49)


def descriptor(batch):
    a = (batch-batch.mean((1,2),keepdims=True))*TAPER
    z = np.log(np.maximum(np.abs(np.fft.rfft2(a))[:,MASK],6))
    return (z-z.mean(1,keepdims=True)).astype('f')


def network():
    return nn.Sequential(nn.Linear(int(MASK.sum()),192),nn.ReLU(),
                         nn.Linear(192,128),nn.ReLU(),nn.Linear(128,len(VECTORS)))


def train():
    torch.manual_seed(37)
    rng = np.random.default_rng(37)
    x,y = [],[]
    for k in TRAIN:
        with np.load(ROOT/f'real{k}.npz') as data:
            frames = np.concatenate((data['low'],clip(k,12,'egitim')[0]))
        for f in frames:
            a = gray(f)
            for j in [0]*4+list(rng.integers(1,len(VECTORS),16)):
                v = VECTORS[j]+rng.uniform(-.22,.22,2) if j else VECTORS[0]
                b = cv.filter2D(a,-1,shutter(*v)) if j else a
                for _ in range(4):
                    i,l = rng.integers(0,97,2)
                    crop = b[i:i+32,l:l+32]
                    x.append(np.rint(crop+rng.normal(0,rng.uniform(0,.6),crop.shape)))
                    y.append(j)
    features = torch.from_numpy(descriptor(np.float32(x)))
    labels = torch.tensor(y,dtype=torch.long)
    net = network()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(26):
        for idx in torch.randperm(len(y)).split(256):
            loss = nn.functional.cross_entropy(net(features[idx]),labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch%5==0:
            print(epoch,len(y),loss.item(),flush=True)
    torch.save(net.state_dict(),ROOT/'direction.pt')


if __name__=='__main__':
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    train()
