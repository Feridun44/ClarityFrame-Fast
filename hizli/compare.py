"""python -m hizli.compare --klip veri/klip/dogrulama --cikti KLASOR ad=model.pt ..."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import torch

from hizli.infer import buyut, yukle
from hizli.metrics import algi, doku, izgara, ssim_y
from hizli.model import HizliAg
from hizli.temporal_metrics import gecerli_ciftler, titreme

OLCULER = ("ssim", "algi", "doku", "izgara", "titreme")


def klip_olc(is_):
    """Bir klibin satırlarını ve orta karelerini döndürür. Ayrı süreçte çalışır."""
    d, modeller, cihaz, kare = is_
    torch.set_num_threads(1)
    tip = torch.float16 if cihaz == "mps" else torch.float32
    aglar = {"bikubik": HizliAg().eval().to(cihaz, tip)}
    aglar |= {ad: yukle(yol, cihaz)[0] for ad, yol in modeller.items()}
    lr, hr = (np.load(d / f"{k}.npy")[:kare] for k in ("lr", "hr"))
    sonuc = {ad: np.stack([buyut(net, tip, k, cihaz) for k in lr]) for ad, net in aglar.items()}
    sonuc["orijinal"] = hr
    # Kesmeler orijinalden bulunur, her yöntem aynı kare çiftleriyle ölçülür.
    ciftler = gecerli_ciftler(hr)
    ornek = np.unique(np.linspace(0, len(hr) - 1, 8).round().astype(int))
    satirlar = [dict(klip=d.name, yontem=ad,
                     ssim=np.mean([ssim_y(v[i], hr[i]) for i in ornek]),
                     algi=np.mean([algi(v[i], hr[i]) for i in ornek]),
                     doku=np.mean([doku(v[i]) for i in ornek]),
                     izgara=np.mean([izgara(v[i]) for i in ornek]), titreme=titreme(v, ciftler))
                for ad, v in sonuc.items()]
    return satirlar, np.hstack([v[len(hr) // 2] for v in sonuc.values()])


def karsilastir(klipler, modeller, cikti, cihaz="mps", kare=32, surec=4):
    """Her klibi her modelle büyütür.

    Önce klip, sonra video ortalaması alınır. (yöntem -> ölçüm, (video, yöntem) -> ölçüm) döndürür.
    """
    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    isler = [(p, modeller, cihaz, kare) for p in sorted(Path(klipler).iterdir()) if (p / "hr.npy").exists()]
    with ProcessPoolExecutor(min(surec, len(isler)), get_context("spawn")) as havuz:
        sonuclar = list(havuz.map(klip_olc, isler))
    satirlar, sayfa = [s for r, _ in sonuclar for s in r], {}
    for (d, *_), (_, resim) in zip(isler, sonuclar):
        sayfa.setdefault(d.name.rsplit("_", 1)[0], resim)  # Her videodan bir klip.
    with open(cikti / "olcum.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ("klip", "yontem", *OLCULER))
        w.writeheader()
        w.writerows(satirlar)
    cv2.imwrite(str(cikti / "yanyana.png"), cv2.cvtColor(np.vstack(list(sayfa.values())), cv2.COLOR_RGB2BGR))
    adlar = ["bikubik", *modeller, "orijinal"]
    video = {(v, ad): {o: float(np.nanmean([s[o] for s in satirlar if s["yontem"] == ad
                                            and s["klip"].rsplit("_", 1)[0] == v])) for o in OLCULER}
             for v in sayfa for ad in adlar}
    return {ad: {o: float(np.nanmean([video[v, ad][o] for v in sayfa])) for o in OLCULER}
            for ad in adlar}, video


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", default="veri/klip/dogrulama")
    p.add_argument("--cikti", required=True)
    p.add_argument("modeller", nargs="+", metavar="ad=yol")
    a = p.parse_args()
    ozet, video = karsilastir(a.klip, dict(m.split("=", 1) for m in a.modeller), a.cikti)
    for ad, o in [*((" ".join(k), v) for k, v in video.items()), *ozet.items()]:
        print(f"{ad:14s}", *(f"{k}={v:.4f}" for k, v in o.items()))
