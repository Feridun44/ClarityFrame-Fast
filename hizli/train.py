"""python -m hizli.train --asama {l1,l1devam,vgg,gan} --adim N --cikti YOL [--basla YOL]"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hizli.dataset import Parcalar
from hizli.losses import Ayirt, VGGKaybi
from hizli.model import HizliAg

ASAMALAR = ("l1", "l1devam", "vgg", "gan")


def kaydet(yol, **durum):
    gecici = Path(f"{yol}.tmp")
    torch.save(durum, gecici)
    os.replace(gecici, yol)


def gan_agirligi(kayip, sahte, son):
    """GAN gradyanını son katmanda diğer kayıpların yarısı kadar tutar."""
    a, b = (torch.autograd.grad(k, son, retain_graph=True)[0].norm() for k in (kayip, sahte))
    return (0.5 * a / (b + 1e-6)).clamp(max=1).detach()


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
        net.load_state_dict(d.get("ham", d["model"]))
        opt.load_state_dict(d["opt"])
        no = d["adim"]
    ayni = basla and d["asama"] == asama
    rng = getattr(veri, "rng", None)
    if ayni and d.get("rng") and hasattr(rng, "bit_generator"):
        rng.bit_generator.state = json.loads(d["rng"])
    algi = VGGKaybi(vgg).to(cihaz) if asama in ("vgg", "gan") else None
    gan = asama == "gan"
    if gan:
        ayirt = Ayirt().to(cihaz)
        ayirt_opt = torch.optim.Adam(ayirt.parameters(), lr=2e-4, betas=(0.5, 0.99))
        ort = {k: v.clone() for k, v in net.state_dict().items()}
        son_katman = net.govde[-2].weight
        if ayni:
            ayirt.load_state_dict(d["ayirt"])
            ayirt_opt.load_state_dict(d["ayirt_opt"])
            ort = d["model"]
    kayiplar, t0 = [], time.time()
    for i in range(1, adim + 1):
        lr, hr = (v.to(cihaz) for v in veri.yigin(yigin))
        y = net(lr)
        kayip = F.l1_loss(y, hr)
        if algi:
            kayip = kayip + 0.05 * algi(y, hr)
        if gan:
            ayirt.requires_grad_(False)
            sahte = F.softplus(-ayirt(y)).mean()
            kayip = kayip + gan_agirligi(kayip, sahte, son_katman) * sahte
        deger = kayip.item()
        if not torch.isfinite(torch.tensor(deger)):
            raise FloatingPointError(f"{no + i}. adımda kayıp {deger}")
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        if gan:
            ayirt.requires_grad_(True)
            d_kayip = F.softplus(-ayirt(hr)).mean() + F.softplus(ayirt(y.detach())).mean()
            ayirt_opt.zero_grad(set_to_none=True)
            d_kayip.backward()
            ayirt_opt.step()
            for k, v in net.state_dict().items():
                ort[k].lerp_(v, 0.002)
        kayiplar.append(deger)
        if i % 500 == 0 or i == adim:
            durum = dict(model=net.state_dict(), opt=opt.state_dict(), adim=no + i, asama=asama)
            if hasattr(rng, "bit_generator"):
                durum["rng"] = json.dumps(rng.bit_generator.state)
            if gan:
                durum.update(model=ort, ham=net.state_dict(), ayirt=ayirt.state_dict(),
                             ayirt_opt=ayirt_opt.state_dict())
            kaydet(cikti, **durum)
        if i % 100 == 0:
            son = sum(kayiplar[-100:]) / 100
            bellek = torch.mps.driver_allocated_memory() / 1e9 if cihaz == "mps" else 0
            ek = f" D={d_kayip.item():.3f}" if gan else ""
            print(f"{no + i} kayip={son:.5f}{ek} {(time.time() - t0) / i * 1000:.0f} ms/adim "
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
