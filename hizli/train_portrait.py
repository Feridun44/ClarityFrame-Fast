"""Train Detail 3 on non-identifying texture crops and natural video sequences."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from hizli.akis import KESME
from hizli.dataset import Diziler
from hizli.model import AkisliAg
from hizli.train_detail import loss


def portrait(image, region, rng):
    # Aligned square: face spans x=.25-.75 and y=.25-.75.
    cx, cy = ((.50, .27), (.36, .56), (.53, .72), (.79, .48))[region]
    n = len(image)
    b = int(rng.uniform(.21, .47) * n)
    x, y = np.clip((np.array([cx, cy]) + rng.uniform(-.10, .10, 2))*n - b/2, 0, n-b).astype(int)
    patch = image[y:y+b, x:x+b]
    if rng.random() < .5:
        patch = patch[:, ::-1]
    hr = cv2.resize(patch, (120, 120), interpolation=cv2.INTER_AREA)
    lr = cv2.resize(cv2.GaussianBlur(hr, (5, 5), rng.uniform(.3, 1.4)),
                    (40, 40), interpolation=cv2.INTER_AREA)
    # BGR for JPEG. A small amount of camera processing is common in downloads.
    if rng.random() < .55:
        lr = cv2.addWeighted(lr, 1.45, cv2.GaussianBlur(lr, (5, 5), 1), -.45, 0)
    jpeg = cv2.imencode('.jpg', lr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])[1]
    lr = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    return [torch.from_numpy(a[:, :, ::-1].transpose(2, 0, 1).copy()).float()/255 for a in (lr, hr)]


def batch(data, portraits, rng, index):
    x, y, flow = data.yigin(6)
    for j in range(4):
        pool = portraits[int(j == 2 or (j == 3 and index % 2))]
        region = j if j < 3 else int(rng.integers(4))
        x[j], y[j] = portrait(pool[rng.integers(len(pool))], region, rng)
        flow[j].zero_()
        flow[j, 0].fill_(KESME)
    return x, y, flow


def train(root, steps=1500, device='mps'):
    torch.manual_seed(73)
    pools = {s: [[], []] for s in ('train', 'val')}
    for key, split in json.loads((root / 'split.json').read_text()).items():
        im = cv2.imread(str(root / (key + '.png')))
        if im is None or im.shape != (576, 576, 3):
            raise ValueError(key)
        pools[split][int(key.startswith('b'))].append(im)
    print('pools', {s:list(map(len, p)) for s,p in pools.items()})
    base = torch.load('models/detay.pt', weights_only=True, map_location='cpu')
    net = AkisliAg(**base['mimari'])
    net.load_state_dict(base['model'])
    net.requires_grad_(False)
    net.ince_govde.requires_grad_(True)
    net.to(device)
    opt = torch.optim.Adam(net.ince_govde.parameters(), lr=1.2e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trainset = Diziler(['veri/klip/egitim','veri/klip-doku/egitim','veri/klip-internet/egitim'], 73, 3, 40, aday=3)
    valset = Diziler('veri/klip/dogrulama', 74, 3, 40, aday=3)
    rng = np.random.default_rng(74)
    valid = [batch(valset, pools['val'], rng, i) for i in range(16)]
    rng = np.random.default_rng(73)

    def score(data):
        x, y, flow = (v.to(device) for v in data)
        out = net(x, flow)[:, -1]
        return torch.stack([loss(out[a:b], y[a:b, -1]) for a,b in [(0,2),(2,4),(4,6)]])

    # Penalize subpixel patterns directly, including on very dark tones.
    flat = torch.linspace(.05, .95, 6, device=device)[:, None, None, None].expand(6, 3, 40, 40)
    zero = torch.zeros(6, 2, 40, 40, device=device)
    with torch.no_grad():
        _, state = net.adim(flat, zero)
        for _ in range(3):
            _, state = net.adim(flat, zero, state)

    def grid():
        center = net.adim(flat, zero, state)[0][:, :, 48:72, 48:72]
        return (center - center.mean((2, 3), keepdim=True)).abs().mean()

    best = float('inf')
    tmp = root / 'balanced.pt'
    for i in range(steps+1):
        if i % 100 == 0:
            with torch.no_grad():
                v = torch.stack([score(t) for t in valid]).mean(0).cpu()
            print(i, v.tolist(), 'mean', v.mean().item(), flush=True)
            if v.mean().item() < best:
                best = v.mean().item()
                torch.save(dict(mimari=net.mimari, model=net.state_dict(), step=i,
                                validation=v.tolist(), version=3), tmp)
        if i < steps:
            opt.zero_grad(set_to_none=True)
            errors = score(batch(trainset, pools['train'], rng, i))
            value = .2*errors[0] + .2*errors[1] + .6*errors[2] + .25*grid()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.ince_govde.parameters(), .1)
            opt.step()
            schedule.step()
    if not torch.load(tmp, weights_only=True, map_location='cpu')['step']:
        raise RuntimeError('No improvement')
    tmp.replace('models/detay3.pt')


if __name__ == '__main__':
    import sys
    train(Path(sys.argv[1]))
