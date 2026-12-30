"""python -m hizli.yazi_olc: modellerin yazı ve simge bölgelerinde gerçeğe yakınlığını ölçer."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from hizli.infer import yukle
from hizli.metrics import ssim_y
from hizli.yazi_klip import iz


def bikubik(lr):
    return [cv2.resize(k, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) for k in lr]


def buyut(yol, cihaz):
    net, tip = yukle(yol, cihaz)

    @torch.no_grad()
    def calis(lr, akis):
        durum, cikti = None, []
        for k, a in zip(lr, akis):
            x = torch.from_numpy(k.copy()).to(cihaz).permute(2, 0, 1)[None].to(tip) / 255
            y, durum = net.adim(x, torch.from_numpy(a.astype("float32")).to(cihaz).permute(2, 0, 1)[None], durum)
            cikti.append((y[0].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
        return cikti
    return calis


def olc(klipler, kaynak, modeller, cihaz="mps"):
    """Ad başına ortalama. `iz`: yazı içindeki ince ayrıntının örtüşmesi. `ssim`: tüm kare."""
    adlar = ["bikubik", *(Path(m).stem for m in modeller)]
    if len(set(adlar)) != len(adlar):
        raise ValueError(f"Aynı adlı modeller karşılaştırılamaz: {', '.join(adlar)}")
    calisan = {"bikubik": lambda lr, akis: bikubik(lr)} | {Path(m).stem: buyut(m, cihaz) for m in modeller}
    puan = {ad: [] for ad in calisan}
    for d in klipler:
        lr, hr, akis = (np.load(d / f"{n}.npy") for n in ("lr", "hr", "akis"))
        zemin = np.load(kaynak / json.loads((d / "ayar.json").read_text())["kaynak"] / "hr.npy", mmap_mode="r")
        for ad, f in calisan.items():
            y = f(lr, akis)
            puan[ad].append(np.mean([(iz(y[i], hr[i], (hr[i] != zemin[i]).any(-1)), ssim_y(y[i], hr[i]))
                                     for i in range(8, len(hr), 4)], 0))
    return {ad: dict(iz=float(v[0]), ssim=float(v[1])) for ad, v in ((a, np.mean(p, 0)) for a, p in puan.items())}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modeller", nargs="+")
    p.add_argument("--yazi", type=Path, default=Path("veri/klip-yazi/dogrulama"))
    p.add_argument("--klip", type=Path, default=Path("veri/klip/dogrulama"))
    p.add_argument("--cihaz", default="mps")
    a = p.parse_args()
    klipler = sorted(a.yazi.glob("v*_*"))
    if not klipler:
        p.error(f"Klip yok: {a.yazi}")
    print(f"{len(klipler)} klip")
    for ad, v in olc(klipler, a.klip, a.modeller, a.cihaz).items():
        print(f"{ad:12} yazi={v['iz']:.4f} ssim={v['ssim']:.4f}")
