"""Detail 7: supervise consecutive restored frames with a frozen recurrent core."""
from pathlib import Path

import torch
import torch.nn.functional as F

from hizli.dataset import Diziler
from hizli.detail5 import Detail5
from hizli.losses import titreme_kaybi
from hizli.train_motion import metric


def pools(root, train):
    part = 'train' if train else 'val'
    split = 'egitim' if train else 'dogrulama'
    scenes = [Path('veri') / ('klip' + suffix) / split
              for suffix in ('', '-4k', '-dusuk', '-internet', '-temiz', '-doku')]
    scenes = [p for p in scenes if p.is_dir() and next(p.glob('*/hr.npy'), None)]
    return [Diziler(p, (710 if train else 1710) + i, 5, 32, aday=3)
            for i, p in enumerate([root/part/'face', scenes, root/part/'sign'])]


def batch(data, device):
    return tuple(torch.cat(v).to(device) for v in zip(*(d.yigin(2) for d in data)))


def restore(net, x, flow):
    state = None
    with torch.no_grad():
        for t in range(x.size(1)-2):
            _, state = net.adim(x[:, t], flow[:, t], state)
    out = []
    for t in (-2, -1):
        y, state = net.adim(x[:, t], flow[:, t], state)
        out.append(y)
    return torch.stack(out, 1)


def texture(x):
    lum = x.mean(1, keepdim=True)
    high = lum - F.avg_pool2d(lum, 5, 1, 2, count_include_pad=False)
    return F.avg_pool2d(high.abs(), 5, 1, 2, count_include_pad=False)


def errors(net, x, target, flow):
    output = restore(net, x, flow)
    target = target[:, -2:]
    pred, ref = output.flatten(0, 1), target.flatten(0, 1)
    # Match the reference contrast locally, including smooth skin and blank fields.
    contrast = (texture(pred) - texture(ref)).abs()[:, :, 12:-12, 12:-12].mean((1, 2, 3))
    spatial = (metric(pred, ref) + .65 * contrast).reshape(3, 4).mean(1)
    temporal = titreme_kaybi(output-target, flow[:, -2:], x[:, -2:])
    return torch.cat((spatial, temporal.reshape(1)))


def configure(net):
    net.requires_grad_(False)
    modules = [(net.refine, .00010), (net.experts, .00008), (net.router, .00003),
               (net.ince_govde, .000018), (net.ince_giris, .000018), (net.cikis, .000012)]
    return [{'params': list(module.requires_grad_(True).parameters()), 'lr': lr}
            for module, lr in modules]


def train(root=Path('veri/v7'), steps=3000, device='mps'):
    torch.manual_seed(707)
    saved = torch.load('models/detay6.pt', map_location='cpu', weights_only=True)
    net = Detail5(**saved['mimari'])
    net.load_state_dict(saved['model'])
    net.to(device)
    opt = torch.optim.AdamW(configure(net))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    data, val = pools(root, True), pools(root, False)
    for group in (data, val):
        print('clips', [(len(d.yollar), len(d.adlar)) for d in group])
    assert set(data[1].adlar).isdisjoint(val[1].adlar)
    valid = [batch(val, device) for _ in range(20)]
    best = 1.
    for i in range(steps+1):
        if i % 150 == 0:
            with torch.no_grad():
                scores = torch.stack([errors(net, *b) for b in valid]).mean(0)
                if i == 0:
                    baseline = scores.clamp_min(1e-7)
                ratio = scores / baseline
                value = (.8*ratio.mean() + .2*ratio.max()).item()
                print(i, ratio.tolist(), value, flush=True)
                if value < best and ratio.max().item() <= 1.003:
                    best = value
                    torch.save(dict(version=7, step=i, mimari=net.mimari, model=net.state_dict(),
                                    validation=scores.tolist(), baseline=baseline.tolist()), root/'best.pt')
        if i == steps:
            break
        opt.zero_grad(set_to_none=True)
        ratio = errors(net, *batch(data, device)) / baseline
        loss = ratio[:3].mean() + .12*ratio[3]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .3)
        opt.step()
        schedule.step()
    if best >= 1:
        raise RuntimeError('No validation gain')
    (root/'best.pt').replace('models/detay7.pt')


if __name__ == '__main__':
    train()
