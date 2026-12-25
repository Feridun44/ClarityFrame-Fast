"""python -m hizli.train --asama {l1,l1devam,vgg} --adim N --cikti YOL [--basla YOL]"""

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hizli.dataset import Parcalar
from hizli.losses import VGGKaybi
from hizli.model import HizliAg

ASAMALAR = ("l1", "l1devam", "vgg")


def kaydet(yol, net, opt, adim, asama):
    gecici = Path(f"{yol}.tmp")
    torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), adim=adim, asama=asama), gecici)
    os.replace(gecici, yol)


def egit(veri, asama, adim, cikti, basla=None, vgg=None, cihaz="mps", yigin=8):
    """`adim` kadar yeni adım atar, her adımın kaybını döndürür."""
    if asama not in ASAMALAR:
        raise ValueError(asama)
    torch.manual_seed(25)
    net = HizliAg().to(cihaz)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    no = 0
    if basla:
        d = torch.load(basla, map_location=cihaz, weights_only=True)
        net.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        no = d["adim"]
    algi = VGGKaybi(vgg).to(cihaz) if asama == "vgg" else None
    kayiplar, t0 = [], time.time()
    for i in range(1, adim + 1):
        lr, hr = (v.to(cihaz) for v in veri.yigin(yigin))
        y = net(lr)
        kayip = F.l1_loss(y, hr)
        if algi:
            kayip = kayip + 0.05 * algi(y, hr)
        deger = kayip.item()
        if not torch.isfinite(torch.tensor(deger)):
            raise FloatingPointError(f"{no + i}. adımda kayıp {deger}")
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        kayiplar.append(deger)
        if i % 500 == 0 or i == adim:
            kaydet(cikti, net, opt, no + i, asama)
        if i % 100 == 0:
            son = sum(kayiplar[-100:]) / 100
            bellek = torch.mps.driver_allocated_memory() / 1e9 if cihaz == "mps" else 0
            print(f"{no + i} kayip={son:.5f} {(time.time() - t0) / i * 1000:.0f} ms/adim "
                  f"{bellek:.1f} GB", flush=True)
    return kayiplar


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--asama", choices=ASAMALAR, required=True)
    p.add_argument("--adim", type=int, required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--basla")
    p.add_argument("--veri", default="veri/klip/egitim")
    p.add_argument("--vgg", default="veri/agirlik/vgg16-397923af.pth")
    a = p.parse_args()
    # Tohum başlangıca bağlı: iki kol aynı kayıttan başlayınca aynı parçaları görür.
    tohum = torch.load(a.basla, map_location="cpu", weights_only=True)["adim"] if a.basla else 0
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    egit(Parcalar(a.veri, tohum), a.asama, a.adim, a.cikti, a.basla, a.vgg)
