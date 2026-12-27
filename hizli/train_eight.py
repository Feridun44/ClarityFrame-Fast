"""Fit the Detail 8 residual and 2x heads on aligned video and symbol crops."""
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from hizli.detail8 import Detail8, features


def load(root, split):
    with np.load(root/(split+'.npz')) as data:
        low, pred, target, tag = (data[k] for k in ('low', 'pred', 'target', 'tag'))
    inputs = np.stack([features(*zip(l, p)) for l,p in zip(low, pred)])
    return torch.from_numpy(inputs).half(), torch.from_numpy(target[:, None]), tag


def measure(a, b):
    # Penalize displaced strokes and missing contrast, including at image borders.
    delta = a-b
    err = delta.abs()+1.2*delta.square()
    for axis in (2,3):
        err = err + .22*F.pad(delta.diff(dim=axis).abs(),
                               (0,1,0,0) if axis == 3 else (0,0,0,1))
    return err.mean((1,2,3))


def scores(model, x, y):
    small = F.avg_pool2d(y, 2)
    return torch.stack((measure(model(x), y), measure(model(small, True), y)), 1)


def train(root=Path('veri/v8'), steps=2400, device='mps'):
    cv2.setNumThreads(1)
    torch.manual_seed(813)
    rng = np.random.default_rng(813)
    net = Detail8().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    vx,vy,tags = load(root,'dogrulama')
    tx,ty,groups = load(root,'egitim')
    def norm(x):
        return x.to(device,torch.float32)/255
    best = [1.,1.]
    chosen = {}
    for i in range(steps+1):
        if i%150 == 0:
            with torch.no_grad():
                raw = torch.cat([scores(net,norm(a),norm(b)).cpu()
                                 for a,b in zip(vx.split(12),vy.split(12))])
                err = torch.stack([raw[tags==k].mean(0) for k in range(5)])
                if not i:
                    base = err.clamp_min(1e-7)
                ratio = err/base
                print(i, ratio.T.numpy().round(5).tolist(), flush=True)
                for j, head in enumerate(('restore','up')):
                    value = float(.85*ratio[:,j].mean()+.15*ratio[:,j].max())
                    if value < best[j] and ratio[:,j].max() <= 1.01:
                        best[j] = value
                        chosen[head] = (i, {k:v.detach().cpu() for k,v in getattr(net,head).state_dict().items()}, ratio[:,j].tolist())
                        torch.save(chosen[head], root/(head+'.pt'))
        if i == steps:
            break
        ids = rng.integers(len(groups),size=10)
        x,y = norm(tx[ids]),norm(ty[ids])
        a,b = rng.integers(0,17,2)*3
        x,y = x[:,:,a:a+96,b:b+96],y[:,:,a:a+96,b:b+96]
        if rng.random()<.5:
            x,y = x.flip(3),y.flip(3)
        opt.zero_grad(set_to_none=True)
        loss = scores(net,x,y).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.2)
        opt.step()
        schedule.step()
    if max(best)>=1:
        raise RuntimeError('Missing validation gain')
    weights = {}
    for name in ('restore','up'):
        n,state,ratio = torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)
        print(name,n,ratio)
        weights.update({name+'.'+k:v for k,v in state.items()})
    torch.save(weights, 'models/detay8.pt')


if __name__ == '__main__':
    train()
