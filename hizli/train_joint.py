"""Fine-tune the three Detail 5 experts through their final routed prediction."""
from pathlib import Path

import torch

from hizli.detail5 import Detail5
from hizli.train_experts import batch, pools
from hizli.train_motion import metric


def joint_error(net, features, base, target):
    output = net.mix(features, base)
    # Penalize false strokes and missing gradients equally.
    diff = (output - target)[:, :, 12:-12, 12:-12]
    grad = sum(diff.diff(dim=d).abs().mean((1, 2, 3)) for d in (2, 3))
    return (metric(output, target) + .18 * grad).reshape(3, 2).mean(1)


def train(root=Path('veri/v6'), steps=1600, device='mps'):
    torch.manual_seed(606)
    saved = torch.load('models/detay5.pt', map_location='cpu', weights_only=True)
    net = Detail5(**saved['mimari'])
    net.load_state_dict(saved['model'])
    net.requires_grad_(False)
    net.experts.requires_grad_(True)
    net.router.requires_grad_(True)
    net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': net.experts.parameters(), 'lr': .00009},
                             {'params': net.router.parameters(), 'lr': .000045}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    training, validation = pools(root, True), pools(root, False)
    print('clips', [len(d.yollar) for d in training], [len(d.yollar) for d in validation])
    valid = [batch(net, validation, device) for _ in range(32)]
    best = 1.
    for i in range(steps + 1):
        if i % 100 == 0:
            with torch.no_grad():
                errors = torch.stack([joint_error(net, *v) for v in valid]).mean(0)
                if i == 0:
                    scales = errors
                ratios = errors / scales
                score = (.75 * ratios.mean() + .25 * ratios.max()).item()
                print(i, ratios.tolist(), score, flush=True)
                if score < best and ratios.max().item() <= 1.002:
                    best = score
                    torch.save(dict(version=6, step=i, mimari=net.mimari, model=net.state_dict(),
                                    validation=errors.tolist(), baseline=scales.tolist()), root/'best.pt')
        if i == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = (joint_error(net, *batch(net, training, device)) / scales).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, .3)
        opt.step()
        schedule.step()
    if best >= 1:
        raise RuntimeError('No validation gain')
    (root/'best.pt').replace('models/detay6.pt')


if __name__ == '__main__':
    train()
