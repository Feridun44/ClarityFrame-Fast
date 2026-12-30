"""python -m hizli.train_akisli --adim TOPLAM --cikti YOL

Çıktı varsa kaldığı yerden sürer. `--basla` verilen modelden başlar, istenen blok sayısına derinleştirir.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from hizli.dataset import Diziler
from hizli.model import AkisliAg
from hizli.train import kaydet


def _ayar(veri, yigin):
    ayar = [veri.kare, veri.boy, yigin]
    if veri.oran is not None:
        ayar.append(veri.oran)
    return ayar


def _denetle(d, mimari, adim, ayar, cikti):
    if d["mimari"] != mimari or d["toplam"] != adim or d["ayar"] != ayar:
        raise ValueError(f"{cikti} başka ayarlarla eğitilmiş")


def genislet(yol, kanal, blok):
    """`yol`daki modeli yükler. Eklenen bloklar etkisiz başlar: ilk çıktı eski modelinkidir."""
    d = torch.load(yol, map_location="cpu", weights_only=True)
    m = d["mimari"]
    if m["kanal"] != kanal or m["blok"] > blok:
        raise ValueError(f"{yol} {kanal} kanal, {blok} bloğa genişletilemez: {m}")
    net = AkisliAg(kanal, blok, m.get("ince", 0))
    net.load_state_dict(net.state_dict() | d["model"])
    for b in net.govde[2 + m["blok"]:]:
        torch.nn.init.zeros_(b.govde[-1].weight)
        torch.nn.init.zeros_(b.govde[-1].bias)
    return net


def piksel_kaybi(y, hr):
    return ((y - hr).square() + 1e-6).sqrt().mean()


def egit(veri, cikti, adim, dur=None, kanal=48, blok=8, yigin=4, cihaz="mps", kayit=250, hiz=4e-4,
         basla=None, ara=2500, net=None, kayip_bul=piksel_kaybi):
    """`net`: hazır başlangıç modeli, `kanal`, `blok` ve `basla` yerine geçer. Öğrenme hızı `adim` boyunca kosinüsle düşer. `dur`: bu çağrının duracağı adım.
    Her `ara` adımda modelin ayrı bir kopyası kalır."""
    cikti = Path(cikti)
    torch.manual_seed(25)
    net = (net or (genislet(basla, kanal, blok) if basla else AkisliAg(kanal, blok))).to(cihaz)
    opt = torch.optim.Adam(net.parameters(), lr=hiz)
    ort = {k: v.clone() for k, v in net.state_dict().items()}
    no, ayar = 0, _ayar(veri, yigin)
    if cikti.exists():
        d = torch.load(cikti, map_location=cihaz, weights_only=True)
        _denetle(d, net.mimari, adim, ayar, cikti)
        net.load_state_dict(d["ham"])
        opt.load_state_dict(d["opt"])
        ort, no = d["model"], d["adim"]
        veri.rng.bit_generator.state = json.loads(d["rng"])
    son, kayiplar, t0, ilk = dur or adim, [], time.time(), no
    while no < son:
        for g in opt.param_groups:
            g["lr"] = 1e-6 + (hiz - 1e-6) * min(1, (no + 1) / 200) * (1 + math.cos(math.pi * no / adim)) / 2
        lr, hr, akis = (v.to(cihaz) for v in veri.yigin(yigin))
        kayip = kayip_bul(net(lr, akis), hr)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        deger = kayip.item()
        if not math.isfinite(deger):
            raise FloatingPointError(f"{no + 1}. adımda kayıp {deger}")
        opt.step()
        no += 1
        for k, v in net.state_dict().items():
            ort[k].lerp_(v, 0.002 if no > 1000 else 0.02)
        kayiplar.append(deger)
        if no % kayit == 0 or no == son:
            kaydet(cikti, model=ort, ham=net.state_dict(), opt=opt.state_dict(), adim=no, toplam=adim,
                   ayar=ayar, mimari=net.mimari, rng=json.dumps(veri.rng.bit_generator.state))
        if no % ara == 0:
            kaydet(cikti.with_name(f"{cikti.stem}-{no:05}.pt"), model=ort, mimari=net.mimari)
        if no % 100 == 0:
            bellek = torch.mps.driver_allocated_memory() / 1e9 if cihaz == "mps" else 0
            k = kayiplar[-100:]
            print(f"{no} kayip={sum(k) / len(k):.5f} {(time.time() - t0) / (no - ilk) * 1000:.0f} ms/adim "
                  f"{bellek:.1f} GB", flush=True)
    return kayiplar


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adim", type=int, required=True)
    p.add_argument("--dur", type=int)
    p.add_argument("--cikti", required=True)
    p.add_argument("--kanal", type=int, default=48)
    p.add_argument("--blok", type=int, default=8)
    p.add_argument("--kare", type=int, default=10)
    p.add_argument("--yigin", type=int, default=4)
    p.add_argument("--hiz", type=float, default=4e-4)
    p.add_argument("--basla")
    p.add_argument("--veri", nargs="+", default=["veri/klip/egitim"])
    p.add_argument("--oran", nargs="+", type=float)
    a = p.parse_args()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    veri = Diziler(a.veri, 0, a.kare, oran=a.oran)
    egit(veri, a.cikti, a.adim, a.dur, a.kanal, a.blok, a.yigin, hiz=a.hiz, basla=a.basla)
