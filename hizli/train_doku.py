"""Akışlı modele yalnız temiz dizilerde doku öğret."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from hizli.dataset import Diziler
from hizli.harman import baslat
from hizli.losses import UAyirt, izgara_kaybi, titreme_kaybi
from hizli.train import kaydet
from hizli.train_gan import ORNEK

ADET = (2, 1, 1)
G_HIZ, D_HIZ = 3e-5, 1e-4
BETALAR = (.9, .99)
ESLEME, GAN, IZGARA = .10, .15, 2.
EMA = .998
AGIRLIK_UST = .1  # Ölçülen: sağlıklı ağırlık .02-.05, sınırsızken 15'e çıkıp ayırt ediciyi çökertti.


def _denetle(hiz, gan, esleme):
    for ad, deger in (("hiz", hiz), ("gan", gan), ("esleme", esleme)):
        if not math.isfinite(deger) or deger < 0:
            raise ValueError(f"--{ad} sonlu ve negatif olmayan bir sayı olmalı")


def _temiz(y, hr, sec, lr=None):
    return tuple(v[:ADET[0], sec].flatten(0, 1) if v is not None else None for v in (y, hr, lr))


def doku_kaybi(ayirt, y, hr, sec, lr=None, kosullu=False):
    """Sabit ayırt edicide kanal ölçeğine göre L1 ve üretici GAN kaybı."""
    p, q, kosul = _temiz(y, hr, sec, lr if kosullu else None)
    with torch.no_grad():
        _, hedef = ayirt(q, lr=kosul, ozellik=True)
    puan, ozellik = ayirt(p, lr=kosul, ozellik=True)
    fark = []
    for a, b in zip(ozellik, hedef):
        olcek = b.abs().mean((0, 2, 3)).clamp_min(1e-4)
        fark.append(((a - b).abs().mean((0, 2, 3)) / olcek).mean())
    return torch.stack(fark).mean(), F.softplus(-puan).mean()


def _agirlik(taban, gan, net, oran):
    # İnce kol ve ana çıkışın paylaştığı son artık blok.
    w = net.govde[-1].govde[-1].weight
    a, b = (torch.autograd.grad(k, w, retain_graph=True)[0].norm() for k in (taban, gan))
    return (oran * a / (b + 1e-6)).clamp_max(AGIRLIK_UST).detach()


def _adim(net, ayirt, opt, d_opt, yigin, sec, ramp, gan_oran=GAN, esleme_oran=ESLEME, kosullu=False):
    lr, hr, akis = yigin
    opt.zero_grad(set_to_none=True)
    d_opt.zero_grad(set_to_none=True)
    y = net(lr, akis)
    hata = y - hr
    piksel = (hata.square() + 1e-6).sqrt().mean()
    titreme = titreme_kaybi(hata, akis, lr)
    izgara = izgara_kaybi(hata)
    kayip = piksel + titreme + IZGARA * izgara

    p, q, kosul = _temiz(y.detach(), hr, sec, lr if kosullu else None)
    d_kayip = F.softplus(-ayirt(q, lr=kosul)).mean() + F.softplus(ayirt(p, lr=kosul)).mean()
    d_kayip.backward()
    torch.nn.utils.clip_grad_norm_(ayirt.parameters(), 10, error_if_nonfinite=True)

    esleme = agirlik = gan = y.new_zeros(())
    if ramp > 0:
        # Gerçek ve üretilmiş karelerde spektral normalizasyon aynı kalsın.
        ayirt.eval().requires_grad_(False)
        esleme, gan = doku_kaybi(ayirt, y, hr, sec, lr, kosullu)
        kayip = kayip + esleme_oran * esleme
        agirlik = _agirlik(kayip, gan, net, gan_oran * ramp)
        kayip = kayip + agirlik * gan
        ayirt.train().requires_grad_(True)
    kayip.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
    iz = torch.stack((kayip, piksel, titreme, izgara, esleme, agirlik, gan, d_kayip)).detach().cpu().tolist()
    if not all(map(math.isfinite, iz)):
        raise FloatingPointError(f"Sonlu olmayan kayıp: {iz}")
    opt.step()
    d_opt.step()
    return iz


def egit(havuzlar, basla, cikti, adim=10000, dur=None, cihaz="mps", kayit=250, ara=500,
         isinma=500, artis=1000, ince=8, ayirt_kanal=48, hiz=G_HIZ, gan=GAN, esleme=ESLEME,
         kosullu=False):
    """Havuz sırası temiz, orta, zor. Duraklar aynı toplam adımı kullanır."""
    _denetle(hiz, gan, esleme)
    cikti = Path(cikti)
    if len(havuzlar) != 3 or len({(v.kare, v.boy) for v in havuzlar}) != 1:
        raise ValueError("Aynı boyda üç havuz gerekli")
    temiz = havuzlar[0]
    son = adim if dur is None else dur
    if not 0 < son <= adim or temiz.kare < ORNEK or temiz.boy % 8 or artis <= 0:
        raise ValueError("Geçersiz adım, kare sayısı veya kırpım boyu")
    torch.manual_seed(25)
    net = baslat(torch.load(basla, map_location="cpu", weights_only=True), ince).to(cihaz)
    ayirt = UAyirt(ayirt_kanal, kosullu=kosullu).to(cihaz)
    opt = torch.optim.Adam(net.parameters(), lr=hiz, betas=BETALAR)
    d_opt = torch.optim.Adam(ayirt.parameters(), lr=D_HIZ, betas=BETALAR)
    ort = {k: v.clone() for k, v in net.state_dict().items()}
    liste = [hashlib.sha256(json.dumps(v.yollar).encode()).hexdigest() for v in havuzlar]
    ayar = dict(liste=liste, kare=temiz.kare, boy=temiz.boy, adet=ADET, ornek=ORNEK,
                isinma=isinma, artis=artis, ayirt_kanal=ayirt_kanal, g=hiz, d=D_HIZ,
                betalar=BETALAR, esleme=esleme, gan=gan, izgara=IZGARA, ema=EMA, agirlik_ust=AGIRLIK_UST,
                basla=str(Path(basla).resolve()))
    if kosullu:
        ayar["kosullu"] = True
    if temiz.aday > 1:
        ayar["aday"] = temiz.aday
    no = 0
    if cikti.exists():
        d = torch.load(cikti, map_location="cpu", weights_only=True)
        if d["mimari"] != net.mimari or d["toplam"] != adim or d["ayar"] != ayar:
            raise ValueError(f"{cikti} başka ayarlarla eğitilmiş")
        for nesne, ad in ((net, "ham"), (opt, "opt"), (ayirt, "ayirt"), (d_opt, "ayirt_opt")):
            nesne.load_state_dict(d[ad])
        ort = {k: v.to(cihaz) for k, v in d["model"].items()}
        no = d["adim"]
        for v, durum in zip(havuzlar, json.loads(d["rng"]), strict=True):
            v.rng.bit_generator.state = durum
        del d

    cikti.parent.mkdir(parents=True, exist_ok=True)
    ilk, t0, izler = no, time.monotonic(), []
    while no < son:
        parcalar = [v.yigin(n) for v, n in zip(havuzlar, ADET)]
        yigin = tuple(torch.cat(k).to(cihaz) for k in zip(*parcalar))
        sec = temiz.rng.choice(temiz.kare, ORNEK, replace=False).tolist()
        ramp = min(1., max(0., (no + 1 - isinma) / artis))
        izler.append(_adim(net, ayirt, opt, d_opt, yigin, sec, ramp, gan, esleme, kosullu))
        no += 1
        for k, v in net.state_dict().items():
            ort[k].lerp_(v, 1 - EMA)
        if no % kayit == 0 or no == son:
            kaydet(cikti, model=ort, ham=net.state_dict(), mimari=net.mimari, opt=opt.state_dict(),
                   ayirt=ayirt.state_dict(), ayirt_opt=d_opt.state_dict(), adim=no, toplam=adim,
                   ayar=ayar, rng=json.dumps([v.rng.bit_generator.state for v in havuzlar]))
        if no % ara == 0:
            kaydet(cikti.with_name(f"{cikti.stem}-{no:05}.pt"), model=ort, mimari=net.mimari)
        if no % 100 == 0:
            ms = (time.monotonic() - t0) * 1000 / (no - ilk)
            k, p, t, i, e, agirlik, g, d_k = (sum(v) / len(v) for v in zip(*izler[-100:]))
            print(f"{no} kayip={k:.4f} piksel={p:.4f} titreme={t:.4f} izgara={i:.5f} "
                  f"esleme={e:.4f} gan={g:.5f} agirlik={agirlik:.5f} D={d_k:.3f} {ms:.0f} ms/adim", flush=True)
    return izler


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for ad in ("temiz", "orta", "zor"):
        p.add_argument("--" + ad, nargs="+", required=True)
    p.add_argument("--basla", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adim", type=int, default=10000)
    p.add_argument("--dur", type=int)
    p.add_argument("--hiz", type=float, default=G_HIZ)
    p.add_argument("--gan", type=float, default=GAN, help="GAN gradyanının temel kayba oranı")
    p.add_argument("--esleme", type=float, default=ESLEME)
    p.add_argument("--kosullu", action="store_true")
    p.add_argument("--aday", type=int, default=1)
    a = p.parse_args()
    if a.aday < 1:
        p.error("--aday en az 1 olmalı")
    _denetle(a.hiz, a.gan, a.esleme)
    havuzlar = [Diziler(a.temiz, 1, aday=a.aday), Diziler(a.orta, 2), Diziler(a.zor, 3)]
    egit(havuzlar, a.basla, a.cikti, a.adim, a.dur, hiz=a.hiz, gan=a.gan, esleme=a.esleme, kosullu=a.kosullu)
