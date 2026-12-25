"""python -m hizli.train_gan --basla akisli.pt --adim TOPLAM --cikti YOL

Akışlı modeli GAN ve titreme kaybıyla sürdürür. Çıktı varsa kaldığı yerden devam eder.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hizli.dataset import Diziler
from hizli.losses import UAyirt, izgara_kaybi, titreme_kaybi
from hizli.model import AkisliAg
from hizli.train import gan_agirligi, kaydet

ORNEK = 3  # Her diziden ayırt ediciye giren kare sayısı.


def egit(veri, basla, cikti, adim, dur=None, yigin=4, cihaz="mps", kayit=250, ara=2500,
         hiz=1e-4, titreme=1.0, izgara=2.0, isinma=500, ayirt_kanal=48,
         ince=8, gan=0.5, guven=False):
    """`dur`: bu çağrının duracağı adım. Her `ara` adımda modelin ayrı bir kopyası kalır."""
    cikti = Path(cikti)
    torch.manual_seed(25)
    b = torch.load(basla, map_location="cpu", weights_only=True)
    net = AkisliAg(**b["mimari"] | dict(ince=ince)).to(cihaz)
    eksik = net.load_state_dict(b["model"], strict=False)
    if eksik.unexpected_keys or any(not k.startswith("ince_") for k in eksik.missing_keys):
        raise ValueError(f"{basla} uyumsuz: {eksik}")
    ayirt = UAyirt(ayirt_kanal).to(cihaz)
    opt = torch.optim.Adam(net.parameters(), lr=hiz, betas=(0.9, 0.99))
    ayirt_opt = torch.optim.Adam(ayirt.parameters(), lr=hiz, betas=(0.9, 0.99))
    ort = {k: v.clone() for k, v in net.state_dict().items()}
    liste = hashlib.sha256("\n".join(veri.yollar).encode()).hexdigest()
    no, ayar = 0, dict(kare=veri.kare, boy=veri.boy, yigin=yigin, liste=liste, hiz=hiz, titreme=titreme,
                       isinma=isinma, gan=gan, izgara=izgara, guven=guven)
    if cikti.exists():
        d = torch.load(cikti, map_location=cihaz, weights_only=True)
        if d["mimari"] != net.mimari or d["toplam"] != adim or dict(guven=False) | d["ayar"] != ayar:
            raise ValueError(f"{cikti} başka ayarlarla eğitilmiş")
        for hedef, ad in ((net, "ham"), (opt, "opt"), (ayirt, "ayirt"), (ayirt_opt, "ayirt_opt")):
            hedef.load_state_dict(d[ad])
        ort, no = d["model"], d["adim"]
        veri.rng.bit_generator.state = json.loads(d["rng"])
    son, izler, t0, ilk = dur or adim, [], time.time(), no
    while no < son:
        for g in (*opt.param_groups, *ayirt_opt.param_groups):
            # Son yarıda onda bire iner.
            g["lr"] = hiz * min(1, 0.1 ** ((no / adim - 0.5) * 2))
        lr, hr, akis = (v.to(cihaz) for v in veri.yigin(yigin))
        sec = veri.rng.choice(lr.shape[1], ORNEK, replace=False).tolist()
        y = net(lr, akis)
        piksel = ((y - hr).square() + 1e-6).sqrt().mean()
        titrek = titreme_kaybi(y - hr, akis, lr if guven else None)
        p, q = y[:, sec].flatten(0, 1), hr[:, sec].flatten(0, 1)
        kayip = piksel + titreme * titrek
        agirlik = 0
        if no >= isinma:  # Önce ayırt edici öğrenir.
            ayirt.requires_grad_(False)
            sahte = F.softplus(-ayirt(p)).mean()
            agirlik = gan_agirligi(kayip, sahte, net.son_katman.weight) * gan / 0.5
            kayip = kayip + agirlik * sahte
            ayirt.requires_grad_(True)
        iz_kaybi = izgara_kaybi(y - hr)
        kayip = kayip + izgara * iz_kaybi  # GAN ağırlığı hesabına girmez, yoksa GAN da güçlenir.
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        gercek, uydurma = ayirt(q), ayirt(p.detach())
        d_kayip = F.softplus(-gercek).mean() + F.softplus(uydurma).mean()
        ayirt_opt.zero_grad(set_to_none=True)
        d_kayip.backward()
        torch.nn.utils.clip_grad_norm_(ayirt.parameters(), 10, error_if_nonfinite=True)
        iz = [float(v) for v in torch.stack([torch.as_tensor(v, device=cihaz, dtype=torch.float32).detach()
              for v in (kayip, piksel, titrek, agirlik, d_kayip, iz_kaybi)]).cpu()]
        if not all(map(math.isfinite, iz)):
            raise FloatingPointError(f"{no + 1}. adımda kayıp {iz}")
        opt.step()
        ayirt_opt.step()
        no += 1
        for k, v in net.state_dict().items():
            ort[k].lerp_(v, 0.002)
        izler.append(iz)
        if no % kayit == 0 or no == son:
            kaydet(cikti, model=ort, ham=net.state_dict(), opt=opt.state_dict(), ayirt=ayirt.state_dict(),
                   ayirt_opt=ayirt_opt.state_dict(), adim=no, toplam=adim, ayar=ayar, mimari=net.mimari,
                   rng=json.dumps(veri.rng.bit_generator.state))
        if no % ara == 0:
            kaydet(cikti.with_name(f"{cikti.stem}-{no:05}.pt"), model=ort, mimari=net.mimari)
        if no % 100 == 0:
            bellek = torch.mps.driver_allocated_memory() / 1e9 if cihaz == "mps" else 0
            o = [sum(v) / len(v) for v in zip(*izler[-100:])]
            print(f"{no} kayip={o[0]:.4f} piksel={o[1]:.4f} titreme={o[2]:.4f} gan={o[3]:.4f} D={o[4]:.3f} "
                  f"izgara={o[5]:.5f} {(time.time() - t0) / (no - ilk) * 1000:.0f} ms/adim {bellek:.1f} GB", flush=True)
    return izler


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--basla", required=True)
    p.add_argument("--adim", type=int, required=True)
    p.add_argument("--dur", type=int)
    p.add_argument("--cikti", required=True)
    p.add_argument("--kare", type=int, default=10)
    p.add_argument("--gan", type=float, default=0.5)
    p.add_argument("--guven", action="store_true", help="hareketin yanlış tahmin edildiği yerde titreme cezasını azalt")
    p.add_argument("--yigin", type=int, default=4)
    p.add_argument("--veri", nargs="+", default=["veri/klip/egitim", "veri/klip-internet/egitim",
                                                     "veri/klip-youtube/egitim"])
    a = p.parse_args()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    egit(Diziler(a.veri, 1, a.kare), a.basla, a.cikti, a.adim, a.dur, a.yigin, gan=a.gan, guven=a.guven)
