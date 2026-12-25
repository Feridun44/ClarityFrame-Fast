"""python -m hizli.train_akisli --adim TOPLAM --cikti YOL

Çıktı varsa kaldığı yerden sürer.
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


def egit(veri, cikti, adim, dur=None, kanal=48, blok=8, yigin=4, cihaz="mps", kayit=250, hiz=4e-4):
    """Öğrenme hızı `adim` boyunca kosinüsle düşer. `dur`: bu çağrının duracağı adım."""
    cikti = Path(cikti)
    torch.manual_seed(25)
    net = AkisliAg(kanal, blok).to(cihaz)
    opt = torch.optim.Adam(net.parameters(), lr=hiz)
    ort = {k: v.clone() for k, v in net.state_dict().items()}
    no, ayar = 0, [veri.kare, veri.boy, yigin]
    if cikti.exists():
        d = torch.load(cikti, map_location=cihaz, weights_only=True)
        if d["mimari"] != net.mimari or d["toplam"] != adim or d["ayar"] != ayar:
            raise ValueError(f"{cikti} başka ayarlarla eğitilmiş")
        net.load_state_dict(d["ham"])
        opt.load_state_dict(d["opt"])
        ort, no = d["model"], d["adim"]
        veri.rng.bit_generator.state = json.loads(d["rng"])
    son, kayiplar, t0, ilk = dur or adim, [], time.time(), no
    while no < son:
        for g in opt.param_groups:
            g["lr"] = 1e-6 + (hiz - 1e-6) * min(1, (no + 1) / 200) * (1 + math.cos(math.pi * no / adim)) / 2
        lr, hr, akis = (v.to(cihaz) for v in veri.yigin(yigin))
        kayip = ((net(lr, akis) - hr).square() + 1e-6).sqrt().mean()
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
    p.add_argument("--veri", default="veri/klip/egitim")
    a = p.parse_args()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    egit(Diziler(a.veri, 0, a.kare), a.cikti, a.adim, a.dur, a.kanal, a.blok, a.yigin)
