"""python -m hizli.doku_klip: eldeki eğitim videolarının yeni anlarından, dokusu bol bölgeler çıkarır."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from hizli.degrade import internet
from hizli.metrics import _detay
from hizli.prepare_clips import KARE, _bilgi, _oku, kirpim_sec


def dokulu_sec(kare, rng, aday=8):
    """Geçerli `aday` bölge içinden en dokulusunun LR konumu, yoksa None."""
    gri = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY)
    yerler = [k for k in (kirpim_sec(kare, rng) for _ in range(aday)) if k]
    return max(yerler, key=lambda k: _detay(gri[3*k[0]:3*k[0]+384, 3*k[1]:3*k[1]+384]).std(), default=None)


def zamanlar(son, adet):
    """prepare_clips'in `adet` klip için kullandığı anların tam ortaları."""
    return [son * (.05 + .9 * (i + .5) / (adet - 1)) for i in range(adet - 1)]


def cikar(yol, zaman, hedef, oku, tohum):
    hr = oku(yol, zaman)
    if len(hr) != KARE:
        raise ValueError(f"{yol} {zaman} s: {KARE} kare okunamadı")
    rng = np.random.default_rng(tohum)
    # Üçte biri herhangi bir bölgeden: düz alan da görülsün.
    konum = (kirpim_sec if rng.random() < 1 / 3 else dokulu_sec)(hr[KARE // 2], rng)
    if konum is None:
        return f"atlandı {hedef.name}: uygun bölge yok"
    y, x = konum
    lr, ayar = internet(hr, rng)
    ayar.update(x=x, y=y, saniye=zaman)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr[:, y:y+128, x:x+128].copy())
        np.save(p / "hr.npy", hr[:, 3*y:3*y+384, 3*x:3*x+384].copy())
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)
    return hedef.name


def _is(v):
    yol, zaman, hedef, boy, tohum = v
    return cikar(yol, zaman, hedef, lambda y, z: _oku(y, boy, z), tohum)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", type=Path, default=Path("veri/klip"))
    p.add_argument("--ham", type=Path, default=Path("veri/ham"))
    p.add_argument("--cikti", type=Path, default=Path("veri/klip-doku"))
    p.add_argument("--adet", type=int, default=16)
    p.add_argument("--surec", type=int, default=2)
    a = p.parse_args()
    isler = []
    # Yalnızca eğitim videoları: doğrulama videosu eğitime sızmaz.
    for ad in sorted({re.sub(r"_\d+$", "", d.name) for d in (a.klip / "egitim").glob("v*_*")}):
        yol = a.ham / f"{ad}.webm"
        boy, sure, fps = _bilgi(yol)
        for i, z in enumerate(zamanlar(max(0, sure - (KARE + 1) / fps), a.adet)):
            hedef = a.cikti / "egitim" / f"{ad}_{100 + i}"
            if not hedef.exists():
                isler.append((yol, z, hedef, boy, [91, int(ad[1:]), i]))
    with ProcessPoolExecutor(a.surec) as havuz:
        for i, ad in enumerate(havuz.map(_is, isler), 1):
            if i % 16 == 0 or i == len(isler) or ad.startswith("atlandı"):
                print(f"{i}/{len(isler)} {ad}", flush=True)
