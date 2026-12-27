"""Fine-tune the reconstruction layers only. Run from the repository root."""
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from hizli.akis import KESME
from hizli.dataset import Diziler
from hizli.model import AkisliAg


def fibers(rng, size):
    # Low contrast skin-like base with curved fine strands at varying density.
    n = 3 * size
    color = np.array([190, 141, 115]) * rng.uniform(.48, 1.26)
    base = rng.normal(0, 3, (n, n, 1)) + color
    base += cv2.resize(rng.normal(0, 6, (7, 7)), (n, n))[:, :, None]
    high = np.clip(base, 0, 255).astype('uint8')
    angle = rng.uniform(0, 2 * np.pi)
    for _ in range(rng.integers(8, 145)):
        x, y = rng.uniform(0, n, 2)
        a = angle + rng.normal(0, .28)
        t = np.linspace(0, rng.uniform(4, n), 12)
        a = a + t * rng.normal(0, .003)
        pts = np.stack((x + t * np.cos(a), y + t * np.sin(a)), 1).astype('int32')
        cv2.polylines(high, [pts], False, tuple(color * rng.uniform(.15, .95)), 1, cv2.LINE_AA)
    low = cv2.resize(high, (size, size), interpolation=cv2.INTER_AREA)
    buf = cv2.imencode('.jpg', low, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(44, 96))])[1]
    low = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return [torch.from_numpy(a.transpose(2, 0, 1)).float() / 255 for a in (low, high)]


def loss(y, hr):
    y, hr = (a[..., 9:-9, 9:-9] for a in (y, hr))
    pixel = F.l1_loss(y, hr)
    def detail(a):
        lum = .299*a[:, :1] + .587*a[:, 1:2] + .114*a[:, 2:]
        residual = lum - F.avg_pool2d(lum, 5, 1, 2, count_include_pad=False)
        return residual, F.avg_pool2d(residual.abs(), 7, 3)
    a, b = detail(y)
    c, d = detail(hr)
    return pixel + .45*F.l1_loss(a, c) + .30*F.l1_loss(b, d)


def train(steps=350, device='mps'):
    torch.manual_seed(47)
    rng = np.random.default_rng(47)
    base = torch.load('models/hizli.pt', map_location='cpu', weights_only=True)
    net = AkisliAg(**base['mimari'])
    net.load_state_dict(base['model'])
    net.requires_grad_(False)
    net.ince_govde.requires_grad_(True)
    net.to(device)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=6e-5)
    data = Diziler(['veri/klip/egitim', 'veri/klip-doku/egitim'], 47, 3, 32, aday=3)
    val = Diziler('veri/klip/dogrulama', 49, 3, 32, aday=2)
    valid = [val.yigin(4) for _ in range(8)]
    def score(batch):
        x, h, flow = (v.to(device) for v in batch)
        return loss(net(x, flow)[:, -1], h[:, -1])
    best = float('inf')
    candidate = Path('models/detay.tmp')
    for i in range(steps + 1):
        if i % 50 == 0:
            with torch.no_grad():
                v = torch.stack([score(b) for b in valid]).mean().item()
            print(i, 'val', v, flush=True)
            if v < best:
                best = v
                torch.save(dict(mimari=net.mimari, model=net.state_dict(), step=i,
                                validation=v), candidate)
        if i == steps:
            break
        batch = data.yigin(4)
        if i % 2 == 0:
            lo, hi = fibers(rng, 32)
            batch[0][0], batch[1][0] = lo, hi
            batch[2][0].zero_()
            batch[2][0, 0].fill_(KESME)
        opt.zero_grad(set_to_none=True)
        value = score(batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .1)
        opt.step()
        if i % 25 == 0:
            print(i, 'train', value.item(), flush=True)
    if not candidate.exists() or torch.load(candidate, map_location='cpu', weights_only=True)['step'] == 0:
        raise RuntimeError('No validation improvement')
    candidate.replace('models/detay.pt')


if __name__ == '__main__':
    train()
