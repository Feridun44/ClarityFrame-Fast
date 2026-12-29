"""Build paired moving crops from local RGB clips. Never split a source video."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from hizli.akis import akis_bul, KESME
from hizli.anim2 import features
from hizli.train_anim2 import exposure


def sources(roots):
    groups = {}
    for split in ('egitim', 'dogrulama'):
        groups[split] = [p for root in roots for p in sorted((root/split).glob('v*_*'))
                         if (p/'lr.npy').is_file() and (p/'hr.npy').is_file()]
    train, val = ({p.name.split('_')[0] for p in paths} for paths in groups.values())
    if not train or not val or train & val:
        raise ValueError('Missing split or duplicate video across splits')
    print('videos', len(train), len(val), flush=True)
    return groups


def prepare(roots, dest):
    cv.setNumThreads(1)
    groups = sources(roots)
    dest.mkdir(exist_ok=False)
    for split, paths in groups.items():
        rng = np.random.default_rng(900 if split == 'egitim' else 901)
        for i, p in enumerate(paths):
            low, high = (np.load(p/name, mmap_mode='r') for name in ('lr.npy','hr.npy'))
            rows = []
            for j in range(6):
                t = rng.integers(0, len(low)-3)
                frames = list(low[t:t+4])
                # Simulated panning adds a known exposure to half the sequences.
                shift = np.zeros(2)
                if j % 2:
                    shift = rng.uniform(-9,9,2)
                    ratio = rng.uniform(.2,.72)
                    frames = [cv.warpAffine(exposure(a,*shift,ratio),
                              np.float32([[1,0,(k-1)*shift[0]],[0,1,(k-1)*shift[1]]]),
                              (128,128),borderMode=cv.BORDER_REFLECT) for k,a in enumerate(frames)]
                x,y = rng.integers(22,58,2)
                pair = []
                for k in (1,2):
                    inp = features(*frames[k-1:k+2])[:,y:y+48,x:x+48]
                    clean = cv.resize(cv.cvtColor(high[t+k],cv.COLOR_RGB2GRAY),(256,256),
                                      interpolation=cv.INTER_AREA)
                    dx,dy = shift*(k-1)*2
                    clean = cv.warpAffine(clean,np.float32([[1,0,dx],[0,1,dy]]),
                                          (256,256),borderMode=cv.BORDER_REFLECT)
                    target = (clean[2*y:2*y+96,2*x:2*x+96].astype('f')-128)/128
                    phases = target.reshape(48,2,48,2).transpose(1,3,0,2).reshape(4,48,48)
                    pair.append(np.concatenate((inp,phases)))
                motion = akis_bul(frames[2],frames[1])
                if motion[0,0,0] == KESME:
                    continue
                rows.append(np.concatenate((*pair,motion[y:y+48,x:x+48].transpose(2,0,1))))
            if rows:
                np.save(dest/f'{split}-{i:04}-{p.name}.npy',np.asarray(rows,dtype=np.float16))
            if i%50 == 0 or i+1 == len(paths):
                print(split,i+1,len(paths),flush=True)


def load(root, split):
    paths = sorted(root.glob(split+'-*.npy'))
    return torch.from_numpy(np.concatenate([np.load(p, mmap_mode='r') for p in paths]))


def metrics(net, batch, *, images=False):
    pair = batch[:, :18].reshape(-1,9,48,48)
    target = F.pixel_shuffle(pair[:,5:], 2)
    out = net(pair[:,:5])
    residual = out-target
    # Warp the earlier reconstruction error to the next frame. Ignore occlusions.
    flow = F.interpolate(batch[:,18:], scale_factor=2, mode='bilinear', align_corners=False)*2
    axis = torch.arange(96, device=batch.device, dtype=batch.dtype)
    a = (flow[:,0]+axis).round()
    b = (flow[:,1]+axis[:,None]).round()
    valid = (a>=8)&(a<88)&(b>=8)&(b<88)
    index = (b.clamp(0,95)*96+a.clamp(0,95)).long().reshape(len(batch),1,-1)
    def change(t):
        warped = torch.gather(t[::2].flatten(2),2,index).reshape_as(t[1::2])
        return t[1::2]-warped
    trust = valid[:,None] * torch.exp(-change(target).abs()*9)
    motion = (change(residual).abs()*trust)[...,8:-8,8:-8].mean()
    r = residual[...,8:-8,8:-8]
    edge = (r-F.avg_pool2d(r,5,1,2,count_include_pad=False)).abs().mean()
    stats = torch.stack((r.abs().mean(),edge,motion,r.square().mean()))
    return (stats,out,target) if images else stats


def train(root, out, steps, initial=None, temporal_weight=5.):
    from hizli.texture import Texture
    if out.exists() or steps < 1:
        raise ValueError('Choose a new checkpoint path and positive steps')
    torch.manual_seed(712)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Texture()
    if initial:
        model.load_state_dict(torch.load(initial,weights_only=True,map_location='cpu')['model'])
    model.to(device,memory_format=torch.channels_last)
    train_data, val = load(root,'egitim'), load(root,'dogrulama')
    print(device, len(train_data), len(val),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=.00015 if initial else .001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000015)
    best, stale = float('inf'), 0
    for i in range(steps+1):
        if i%200==0 or i==steps:
            with torch.no_grad():
                stats = sum(metrics(model,b.to(device,dtype=torch.float32))*len(b)
                            for b in val.split(12))/len(val)
                l1, band, temporal, mse = stats.tolist()
                score = l1+band+temporal+2*mse
                print(i,'MAE edge temporal MSE',stats.tolist(),'score',score,flush=True)
                if i==0:
                    baseline = stats.tolist()
                    best = score
                elif score<best and all(v<old for v,old in zip(stats.tolist(),baseline)):
                    best,stale = score,0
                    torch.save(dict(model=model.state_dict(),step=i,metrics=stats.tolist()),out)
                    print('saved',i,flush=True)
                else:
                    stale += 1
                    if stale>=4:
                        break
        if i==steps:
            break
        idx = torch.randint(len(train_data),(8,))
        b = train_data.index_select(0,idx).to(device,dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        l1, band, temporal, mse = metrics(model,b)
        (l1 + 1.25*band + temporal_weight*temporal + 2*mse).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        opt.step()
        scheduler.step()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--roots',nargs='+',type=Path)
    parser.add_argument('--steps',type=int,default=4000)
    parser.add_argument('--initial',type=Path)
    parser.add_argument('--temporal-weight',type=float,default=5.)
    args=parser.parse_args()
    if args.roots:
        prepare(args.roots,args.cache)
    train(args.cache,args.out,args.steps,args.initial,args.temporal_weight)
