"""Tek kare ölçümleri. Girdi HWC uint8 RGB."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

AGIRLIK = Path(__file__).resolve().parents[1] / "veri/agirlik/vgg16-397923af.pth"


def _y(a):
    r, g, b = cv2.split(a.astype(np.float32))
    return .2126*r + .7152*g + .0722*b


def ssim_y(a, b) -> float:
    def ort(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    x, y = _y(a), _y(b)
    u, v = ort(x), ort(y)
    c1, c2 = (.01*255)**2, (.03*255)**2
    parlaklik = (2*u*v + c1) / (u*u + v*v + c1)
    kov = ort(x*y) - u*v
    varyans = (ort(x*x) - u*u) + (ort(y*y) - v*v)
    return float(np.mean(parlaklik * (2*kov + c2) / (varyans + c2)))


def _detay(gri):
    x = gri.astype(np.float32)
    return x - cv2.GaussianBlur(x, (0, 0), 2)


def doku(a) -> float:
    return float(_detay(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)).std())


def izgara(a) -> float:
    """3 piksellik desen: komşu farkının sütun ve satır fazına göre oynaması. Doğal görüntüde 0'a yakın."""
    gri = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    oran = []
    for g in (gri, gri.T):
        fark = np.abs(np.diff(g, axis=1)).mean(0)
        faz = [fark[i::3].mean() for i in range(3)]
        oran.append((max(faz) + .05) / (min(faz) + .05) - 1)  # Düz karede 0.
    return float(max(oran))


@lru_cache(maxsize=1)
def _vgg():
    import torch
    from torch import nn

    from .losses import agirlik_yukle

    torch.set_num_threads(1)
    katmanlar = []
    giris = 3
    with torch.random.fork_rng(devices=[]):
        for cikis in (64, 64, None, 128, 128, None, 256, 256, 256):
            if cikis is None:
                katmanlar.append(nn.MaxPool2d(2))
            else:
                katmanlar.extend([nn.Conv2d(giris, cikis, 3, padding=1), nn.ReLU()])
                giris = cikis
    ag = nn.Sequential(*katmanlar)
    agirlik = agirlik_yukle(AGIRLIK)
    ag.load_state_dict({k: agirlik["features." + k] for k in ag.state_dict()})
    cihaz = "mps" if torch.backends.mps.is_available() else "cpu"
    return ag.eval().requires_grad_(False).to(cihaz)


def algi(a, b) -> float:
    import torch
    from torch.nn.functional import normalize

    ag = _vgg()
    cihaz = ag[0].weight.device
    with torch.inference_mode():
        ort = torch.tensor([.485, .456, .406])[:, None, None]
        sapma = torch.tensor([.229, .224, .225])[:, None, None]

        def ozellikler(rgb):
            x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
            x = ((x.float()/255 - ort) / sapma).unsqueeze(0).to(cihaz)
            for i, katman in enumerate(ag):
                x = katman(x)
                if i in (8, 15):  # relu2_2, relu3_3
                    yield normalize(x, dim=1)

        farklar = [(u-v).square().mean() for u, v in zip(ozellikler(a), ozellikler(b))]
        return float(torch.stack(farklar).mean())
