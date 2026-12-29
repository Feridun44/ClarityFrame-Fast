"""Independent supervised experts; select the checkpoint on mixed outputs only."""
from pathlib import Path
import torch
import torch.nn.functional as F

from hizli.dataset import Diziler
from hizli.detail4 import Detail4
from hizli.detail5 import Detail5
from hizli.model import AkisliAg
from hizli.train_motion import metric


def pools(root, train):
    part = 'train' if train else 'val'
    scenes = (['veri/klip/egitim','veri/klip-internet/egitim','veri/klip-doku/egitim',
               'veri/klip-4k/egitim'] if train else ['veri/klip/dogrulama','veri/klip-4k/dogrulama'])
    return [Diziler(d, (534 if train else 790)+i, 4, 36, aday=3)
            for i,d in enumerate([root/part/'face',scenes,root/part/'sign'])]


@torch.no_grad()
def batch(net, datasets, device):
    x,y,flow = [torch.cat(v).to(device) for v in zip(*(d.yigin(2) for d in datasets))]
    state = None
    for t in range(4):
        base,state = AkisliAg.adim(net,x[:,t],flow[:,t],state)
    base = Detail4.enhance(net,x[:,-1],state,base)
    return torch.cat((x[:,-1],state),1),base,y[:,-1]


def losses(net, features, base, target, scales):
    # Branch i receives only examples from its own domain. No shared gradients.
    errors = []
    for i,name in enumerate(net.domains):
        sl = slice(2*i,2*i+2)
        correction = net.experts[name](features[sl])
        err = metric(base[sl]+correction,target[sl]).mean()
        errors.append(err + .015*correction.abs().mean())
    logits = net.logits(features)[:,:,6:-6,6:-6]
    labels = torch.arange(3, device=features.device).repeat_interleave(2)
    ce = F.cross_entropy(logits,labels[:,None,None].expand(-1,*logits.shape[-2:]))
    return (torch.stack(errors)/scales).mean() + .035*ce


def train(root=Path('veri/v5'), steps=2600, device='mps'):
    torch.manual_seed(535)
    saved = torch.load('models/detay4.pt',map_location='cpu',weights_only=True)
    net = Detail5(**saved['mimari'])
    missing, extra = net.load_state_dict(saved['model'],strict=False)
    assert not extra and all(k.startswith(('router.','experts.')) for k in missing)
    net.requires_grad_(False)
    net.experts.requires_grad_(True)
    net.router.requires_grad_(True)
    net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    print('parameters',sum(p.numel() for p in net.parameters()),sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params,lr=.00028)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    training,validation = pools(root,True),pools(root,False)
    print('clips', [len(d.yollar) for d in training], [len(d.yollar) for d in validation])
    valid = [batch(net,validation,device) for _ in range(20)]
    best = 1.
    for i in range(steps+1):
        if i % 100 == 0:
            with torch.no_grad():
                m = torch.stack([metric(net.mix(f,y),h).reshape(3,2).mean(1)
                                 for f,y,h in valid]).mean(0)
                if i == 0:
                    scales = m
                ratio = (m/scales).mean().item()
                print(i,m.tolist(),ratio,flush=True)
                if ratio < best:
                    best = ratio
                    torch.save(dict(version=5,step=i,mimari=net.mimari,model=net.state_dict(),
                                    validation=m.tolist(),baseline=scales.tolist()),root/'best.pt')
        if i == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = losses(net,*batch(net,training,device),scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,.3)
        opt.step()
        schedule.step()
    if best >= 1:
        raise RuntimeError('No validation gain')
    (root/'best.pt').replace('models/detay5.pt')


if __name__ == '__main__':
    train()
