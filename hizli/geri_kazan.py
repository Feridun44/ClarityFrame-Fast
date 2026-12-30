"""python -m hizli.geri_kazan: modeli, SeedVR2 VAE'sinin yumuşattığı girdiden gerçek 1080p'yi kurmaya eğitir."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from hizli.dataset import Diziler
from hizli.iki_yon import frekans_kaybi
from hizli.model import AkisliAg
from hizli.train_akisli import egit, piksel_kaybi


def enerji(y):
    """(..., 3, h, w) görüntünün ince detay miktarı, 16 piksellik bölgelerde."""
    y = y.reshape(-1, *y.shape[-3:])
    gri = (y * y.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    ince = gri - F.avg_pool2d(F.pad(gri, (2, 2, 2, 2), mode="replicate"), 5, 1)
    return (F.avg_pool2d(ince.square(), 16, 8) + 1e-6).sqrt()


def kayip(y, hr):
    """Piksel ve frekans kaybı ortalamaya çeker, enerji terimi bölgesel detay miktarını korur."""
    return piksel_kaybi(y, hr) + .1 * frekans_kaybi(y, hr) + .5 * (enerji(y) - enerji(hr)).abs().mean()


def baslat(yol):
    d = torch.load(yol, map_location="cpu", weights_only=True)
    net = AkisliAg(**d["mimari"])
    net.load_state_dict(d["model"])
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adim", type=int, required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--basla", default="models/hizli.pt")
    p.add_argument("--hiz", type=float, default=1e-4)
    p.add_argument("--kare", type=int, default=8)
    p.add_argument("--yigin", type=int, default=4)
    p.add_argument("--veri", nargs="+", required=True)
    a = p.parse_args()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    egit(Diziler(a.veri, 0, a.kare), a.cikti, a.adim, yigin=a.yigin, hiz=a.hiz, net=baslat(a.basla),
         kayip_bul=kayip, ara=1000)
