"""python -m hizli.compare --klip veri/klip/dogrulama --cikti KLASOR ad=model.pt ..."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from hizli.infer import buyut, yukle
from hizli.metrics import algi, doku, ssim_y
from hizli.model import HizliAg
from hizli.temporal_metrics import titreme

OLCULER = ("ssim", "algi", "doku", "titreme")


def karsilastir(klipler, modeller, cikti, cihaz="mps", kare=32):
    """Her klibi her modelle büyütür. Yöntem başına ortalama ölçümleri döndürür."""
    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    tip = torch.float16 if cihaz == "mps" else torch.float32
    aglar = {"bikubik": HizliAg().eval().to(cihaz, tip)}
    aglar |= {ad: yukle(yol, cihaz)[0] for ad, yol in modeller.items()}
    satirlar, sayfa = [], {}
    for d in sorted(p for p in Path(klipler).iterdir() if (p / "hr.npy").exists()):
        lr, hr = (np.load(d / f"{k}.npy")[:kare] for k in ("lr", "hr"))
        sonuc = {ad: np.stack([buyut(net, tip, k, cihaz) for k in lr]) for ad, net in aglar.items()}
        sonuc["orijinal"] = hr
        orta = len(hr) // 2
        for ad, v in sonuc.items():
            satirlar.append(dict(klip=d.name, yontem=ad, ssim=ssim_y(v[orta], hr[orta]),
                                 algi=algi(v[orta], hr[orta]), doku=doku(v[orta]), titreme=titreme(v)))
        # Sayfada her videodan bir klip.
        sayfa.setdefault(d.name.rsplit("_", 1)[0], np.hstack([v[orta] for v in sonuc.values()]))
    with open(cikti / "olcum.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ("klip", "yontem", *OLCULER))
        w.writeheader()
        w.writerows(satirlar)
    cv2.imwrite(str(cikti / "yanyana.png"), cv2.cvtColor(np.vstack(list(sayfa.values())), cv2.COLOR_RGB2BGR))
    return {ad: {o: float(np.mean([s[o] for s in satirlar if s["yontem"] == ad])) for o in OLCULER}
            for ad in [*aglar, "orijinal"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", default="veri/klip/dogrulama")
    p.add_argument("--cikti", required=True)
    p.add_argument("modeller", nargs="+", metavar="ad=yol")
    a = p.parse_args()
    for ad, o in karsilastir(a.klip, dict(m.split("=", 1) for m in a.modeller), a.cikti).items():
        print(f"{ad:10s}", *(f"{k}={v:.4f}" for k, v in o.items()))
