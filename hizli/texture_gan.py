"""Patch discriminator for fine detail. The discriminator is training-only."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from hizli.texture import load_texture, Refinement
from hizli.train_texture import load, metrics


def band(y):
    return (y-F.avg_pool2d(y,5,1,2,count_include_pad=False))[...,8:-8,8:-8]


def texture_error(pred,target):
    def power(y):
        return (F.avg_pool2d(band(y).square(),8,8)+1e-6).sqrt()
    return (power(pred)-power(target)).abs().mean()


def alignment_loss(pred, target):
    """Penalize displaced detail, ignoring patches with no reference signal."""
    x, y = band(pred), band(target)
    x = x-x.mean((2,3),keepdim=True)
    y = y-y.mean((2,3),keepdim=True)
    energy = y.square().mean((2,3))
    corr = (x*y).mean((2,3)) / ((x.square().mean((2,3))+1e-6)*(energy+1e-6)).sqrt()
    return ((1-corr) * (energy/(energy+.0001))).mean()


def critic():
    return nn.Sequential(nn.Conv2d(1,12,4,2,1), nn.LeakyReLU(.2),
                         nn.Conv2d(12,24,4,2,1), nn.LeakyReLU(.2),
                         nn.Conv2d(24,32,4,2,1), nn.LeakyReLU(.2),
                         nn.Conv2d(32,1,3,1,1))


def train(root, initial, dest, steps, temporal_weight=9., extra=0, texture_weight=1.25, alignment=0.):
    if dest.exists() or steps < 1:
        raise ValueError('Use a new output and positive step count')
    torch.manual_seed(607)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    data, val = load(root,'egitim'), load(root,'dogrulama')
    net = load_texture(initial,device).train()
    for _ in range(extra):
        net.extra.append(Refinement().to(device,memory_format=torch.channels_last))
    disc = critic().to(device,memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.00012)
    judge = torch.optim.AdamW(disc.parameters(), lr=.00025)
    for i in range(steps+1):
        if i%200==0 or i==steps:
            with torch.no_grad():
                total = 0
                for b in val.split(8):
                    stats,pred,target = metrics(net,b.to(device,dtype=torch.float32),images=True)
                    row = torch.cat((stats,texture_error(pred,target)[None],alignment_loss(pred,target)[None]))
                    total = total + row*len(b)
                scores = (total/len(val)).tolist()
                print(i,scores,flush=True)
                if not i:
                    base = scores
                    best = scores[4]
                elif (scores[4]<best and all(x<=1.03*y for x,y in zip(scores[:4],base[:4]))
                      and (not alignment or (scores[5]<base[5] and scores[2]<=base[2]))):
                    best = scores[4]
                    torch.save(dict(model=net.state_dict(),step=i,metrics=scores,depth=len(net.extra)),dest)
                    print('saved',i,flush=True)
            if i==steps:
                break
        b = data.index_select(0,torch.randint(len(data),(6,))).to(device,dtype=torch.float32)
        stats,pred,target = metrics(net,b,images=True)
        fake, real = band(pred)*8, band(target)*8
        judge.zero_grad(set_to_none=True)
        dloss = F.relu(1-disc(real)).mean()+F.relu(1+disc(fake.detach())).mean()
        dloss.backward()
        judge.step()
        disc.requires_grad_(False)
        opt.zero_grad(set_to_none=True)
        l1,edge,temporal,mse = stats
        objective = (l1+edge+temporal_weight*temporal+2*mse+texture_weight*texture_error(pred,target)
                     -.0015*disc(fake).mean())
        if alignment:
            objective = objective + alignment*alignment_loss(pred,target)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
        disc.requires_grad_(True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('initial',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--steps',type=int,default=1600)
    parser.add_argument('--temporal-weight',type=float,default=9.)
    parser.add_argument('--extra',type=int,choices=(0,1,2,3),default=0)
    parser.add_argument('--texture-weight',type=float,default=1.25)
    parser.add_argument('--alignment',type=float,default=0.)
    args=parser.parse_args()
    train(args.cache,args.initial,args.out,args.steps,args.temporal_weight,args.extra,args.texture_weight,args.alignment)
