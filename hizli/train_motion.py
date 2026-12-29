"""Train only the Detail 4 branch. Run from repository root after dataset preparation."""
from pathlib import Path
import torch
from torch.nn import functional as F
from hizli.model import AkisliAg
from hizli.detail4 import Detail4
from hizli.dataset import Diziler


def metric(output, target):
    # Suppress patch boundaries and measure both intensity and stroke errors.
    delta = (output-target)[:, :, 12:-12, 12:-12]
    hf = delta - F.avg_pool2d(delta, 5, 1, 2, count_include_pad=False)
    return (delta.abs() + .55*hf.abs() + 1.5*delta.square()).mean((1,2,3))


def train(root=Path('veri/v4'), steps=2400, device='mps'):
    torch.manual_seed(144)
    base = torch.load('models/detay3.pt', map_location='cpu', weights_only=True)
    net = Detail4(**base['mimari'])
    missing, extra = net.load_state_dict(base['model'], strict=False)
    assert not extra and all(k.startswith('refine.') for k in missing)
    net.requires_grad_(False)
    net.refine.requires_grad_(True)
    net.to(device)
    print('params',sum(p.numel() for p in net.parameters()),sum(p.numel() for p in net.refine.parameters()))
    opt = torch.optim.AdamW(net.refine.parameters(), lr=.00016)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    def pools(split, seed):
        sources = [root/split/'face',root/split/'sign',
                   ['veri/klip/egitim','veri/klip-internet/egitim','veri/klip-doku/egitim']
                   if split == 'train' else 'veri/klip/dogrulama']
        return [Diziler(d,seed+i,4,36,aday=3) for i,d in enumerate(sources)]
    def batch(data):
        return tuple(torch.cat(a) for a in zip(*(d.yigin(2) for d in data)))
    def score(b):
        x, hr, flow = (a.to(device) for a in b)
        state = None
        with torch.no_grad():
            for t in range(x.size(1)):
                y, state = AkisliAg.adim(net, x[:,t], flow[:,t], state)
        result = net.enhance(x[:,-1], state, y)
        return metric(result,hr[:,-1]).reshape(3,2).mean(1)
    training = pools('train',144)
    val = pools('val',183)
    valid = [batch(val) for _ in range(14)]
    best = 1.
    for step in range(steps+1):
        if step%100 == 0:
            with torch.no_grad():
                m = torch.stack([score(b) for b in valid]).mean(0).cpu()
            if step == 0:
                start = m
            ratio = (m/start).mean().item()
            print(step,m.tolist(),ratio,flush=True)
            if ratio < best:
                best = ratio
                torch.save(dict(mimari=net.mimari,model=net.state_dict(),step=step,
                                version=4,validation=m.tolist()),root/'best.pt')
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        errors = score(batch(training))
        (errors/start.to(device)).mean().backward()
        torch.nn.utils.clip_grad_norm_(net.refine.parameters(),.3)
        opt.step()
        schedule.step()
    if best >= 1:
        raise RuntimeError('No improvement')
    (root/'best.pt').replace('models/detay4.pt')


if __name__ == '__main__':
    train()
