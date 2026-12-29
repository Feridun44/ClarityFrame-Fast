"""Fine-tune Tek on moving edges. Validation clips remain separate."""
import argparse
from pathlib import Path

import torch

from hizli.anim2 import Deblur
from hizli.train_anim2 import augment, load, loss


def edge_error(pred, truth, speed):
    # Score signed derivatives so displaced edges and ringing count as errors.
    error = (pred - truth)[..., 8:-8, 8:-8]
    weight = 1 + 2 * speed[..., 8:-8, 8:-8]
    dx = (error[..., 2:] - error[..., :-2]).abs()
    dy = (error[..., 2:, :] - error[..., :-2, :]).abs()
    return ((dx * weight[..., 1:-1]).mean() +
            (dy * weight[..., 1:-1, :]).mean()) / 2


def measures(net, batch):
    x, y = batch[:, :5], batch[:, 5:]
    speed = (x[:, 3:5].square().sum(1, keepdim=True).sqrt() * 3).clamp(max=1)
    out = net(x)
    err = (out-y).square()
    return torch.stack([loss(out, y), edge_error(out, y, speed),
                        err.mean(), (err * speed).mean()])


@torch.no_grad()
def validate(net, valid, device):
    return (sum(measures(net, b.to(device, dtype=torch.float32)) * len(b)
                for b in valid.split(16)) / len(valid)).tolist()


def train(root, initial, dest, steps):
    if dest.exists() or steps < 1:
        raise ValueError('Use a new output path and a positive step count')
    torch.manual_seed(423)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    net = Deblur()
    net.load_state_dict(torch.load(initial, weights_only=True, map_location='cpu')['model'])
    net.to(device, memory_format=torch.channels_last)
    data, valid = load(root, 'train', 18), load(root, 'val')
    opt = torch.optim.AdamW(net.parameters(), lr=3e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-6)
    print(device, len(data), len(valid), flush=True)
    base = validate(net, valid, device)
    print(0, base, flush=True)
    best = base[1]
    for i in range(1, steps+1):
        b = data.index_select(0, torch.randint(len(data), (12,))).to(device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        reconstruction, edges, mse, moving = measures(net, augment(b, i))
        (reconstruction + 2.5*edges + mse + 3*moving).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
        opt.step()
        schedule.step()
        if i % 150 == 0 or i == steps:
            scores = validate(net, valid, device)
            print(i, scores, flush=True)
            if (scores[1] < best and scores[0] <= base[0]*1.005
                    and scores[2] <= base[2]*1.005 and scores[3] <= base[3]*1.005):
                best = scores[1]
                torch.save({'model': net.state_dict(), 'step': i}, dest)
                print('saved', i, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--initial', type=Path, default=Path('models/tek.pt'))
    parser.add_argument('--steps', type=int, default=1800)
    args = parser.parse_args()
    train(args.root, args.initial, args.dest, args.steps)
