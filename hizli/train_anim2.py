"""Train from independent local animation clips, excluding the evaluation video."""
import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from hizli.anim2 import Deblur, features


def exposure(frame, dx, dy, ratio):
    length = np.hypot(dx, dy)*ratio
    if length < .8:
        return frame
    radius = int(np.ceil(length/2))+1
    k = np.zeros((2*radius+1,)*2, np.float32)
    for t in np.linspace(-.5, .5, int(4*length)+5):
        x, y = radius+t*dx*ratio, radius+t*dy*ratio
        i, j = int(x), int(y)
        k[j:j+2,i:i+2] += np.outer([1-y+j, y-j], [1-x+i, x-i])
    return cv.filter2D(frame, -1, k/k.sum())


def sample(frames, rng):
    angle = rng.uniform(-np.pi, np.pi)
    v = rng.uniform(3, 26)
    dx, dy = np.cos(angle)*v, np.sin(angle)*v
    ratio = rng.uniform(.18, .86) if rng.random()>.15 else 0
    images = []
    for i, frame in enumerate(frames):
        r = ratio if i == 1 else ratio*rng.uniform(.35, 1.18)
        a = exposure(frame, dx, dy, r)
        a = cv.warpAffine(a, np.float32([[1,0,(i-1)*dx],[0,1,(i-1)*dy]]),
                          (128,128), borderMode=cv.BORDER_REFLECT)
        if rng.random() < .45:
            a = cv.imdecode(cv.imencode('.jpg', a, [1, int(rng.integers(66,96))])[1], 0)
        images.append(cv.cvtColor(a, cv.COLOR_GRAY2RGB))
    x = features(*images)
    y = (frames[1].astype(np.float32)-128)/128
    return np.concatenate((x,y[None]))[:,24:104,24:104].astype(np.float16)


def build(root, draws=6):
    cv.setNumThreads(1)
    for path in sorted(list(root.glob('*.avi'))+list(root.glob('*.mp4'))):
        hold = path.stem.endswith(('-140','-143','-146','-5'))
        dest = root/(('val-' if hold else 'train-')+path.stem+'.npy')
        if not hold and draws != 6:
            dest = root/f'aug{draws}-{path.stem}.npy'
        if dest.exists():
            continue
        rng = np.random.default_rng(sum((i+1)*ord(c) for i,c in enumerate(path.name)))
        cap = cv.VideoCapture(str(path))
        rows, buffer = [], []
        for i in range(90):
            ok, a = cap.read()
            if not ok:
                break
            if cap.get(cv.CAP_PROP_FPS)>40 and i%2:
                continue
            buffer.append(cv.cvtColor(cv.resize(a,(960,540),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY))
            buffer = buffer[-3:]
            if len(buffer)<3 or i%4:
                continue
            for _ in range(6 if hold else draws):
                x, y = rng.integers([0,0],[832,412])
                patch = [f[y:y+128,x:x+128] for f in buffer]
                if patch[1].std()>8:
                    rows.append(sample(patch,rng))
        cap.release()
        if rows:
            np.save(dest,np.stack(rows))
            print(dest.name,len(rows),flush=True)


def load(root, split, draws=6):
    prefix = f'aug{draws}' if split == 'train' and draws != 6 else split
    files = sorted(root.glob(prefix+'-*.npy'))
    if not files:
        raise ValueError(f'No {split} patches found')
    return torch.from_numpy(np.concatenate([np.load(p, mmap_mode='r') for p in files]))


def loss(pred, target):
    err = pred-target
    inner = err[..., 8:-8,8:-8]
    band = inner-F.avg_pool2d(inner,5,1,2,count_include_pad=False)
    weight = (target[...,8:-8,8:-8]-F.avg_pool2d(target,5,1,2)[...,8:-8,8:-8]).abs()
    weight = 1 + 3*weight.clamp(max=.5)
    return ((inner.abs()+.45*band.abs()+2*inner.square())*weight).mean()


def augment(b, step):
    # Reflect velocity components with the image, keeping the target aligned.
    if step & 1:
        b = b.flip(-1)
        b[:,3].neg_()
    if step & 2:
        b = b.flip(-2)
        b[:,4].neg_()
    if step & 4:
        b = b.transpose(-1,-2)[:,[0,1,2,4,3,5]]
    return b


def train(root, dest, steps, initial=None, draws=6):
    torch.manual_seed(207)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    net = Deblur().to(device, memory_format=torch.channels_last)
    if initial:
        if dest.exists():
            raise FileExistsError(dest)
        net.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True)['model'])
    data, valid = load(root,'train',draws), load(root,'val')
    opt = torch.optim.AdamW(net.parameters(),lr=.000045 if initial else .00055)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000005 if initial else .00006)
    print(device,len(data),len(valid),flush=True)
    best = float('inf')
    start = time.monotonic()
    for step in range(steps+1):
        if step % (100 if initial else 400) == 0 or step == steps:
            with torch.no_grad():
                scores = []
                for b in valid.split(16):
                    b = b.to(device,dtype=torch.float32)
                    y = b[:,5:]
                    pred = net(b[:,:5])
                    scores.append(torch.stack([loss(pred,y),loss(b[:,:1],y),
                                               (pred-y).square().mean(),(b[:,:1]-y).square().mean()])*len(b))
                score,base,mse,raw = (torch.stack(scores).sum(0)/len(valid)).tolist()
                print(step,'loss',round(score,5),'base',round(base,5),'PSNR gain',
                      round(10*np.log10(raw/mse),3),'seconds',round(time.monotonic()-start),flush=True)
                if initial and step == 0:
                    best, original_mse = score, mse
                elif score < best and score < base and (not initial or mse < original_mse):
                    best = score
                    torch.save({'model': net.state_dict(),'step':step}, dest)
        if step == steps:
            break
        b = data.index_select(0,torch.randint(len(data),(12,))).to(device,dtype=torch.float32)
        if initial:
            b = augment(b, step)
        opt.zero_grad(set_to_none=True)
        objective = loss(net(b[:,:5]),b[:,5:])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
        scheduler.step()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--steps',type=int,default=4800)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--draws', type=int, default=6)
    args = parser.parse_args()
    if args.draws < 1 or args.steps < 1:
        parser.error('draws and steps must be positive')
    build(args.root, args.draws)
    if args.out:
        train(args.root,args.out,args.steps,args.initial,args.draws)
