"""python -m hizli.internet_clips: her klibe aynı hedefle internet bozmalı ikinci bir girdi üretir."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hizli.degrade import dusuk, internet
from hizli.prepare_clips import _bilgi, _oku


def cevir(klip, hedef, oku, tohum=None, bozma="internet"):
    """`oku(saniye)` klibin tam karelerini verir. `hr.npy` eski klibe bağlantıdır."""
    a = json.loads((klip / "ayar.json").read_text())
    x, y = a["x"], a["y"]
    tam = oku(a["saniye"])
    if not np.array_equal(tam[:, 3*y:3*y+384, 3*x:3*x+384], np.load(klip / "hr.npy", mmap_mode="r")):
        raise ValueError(f"{klip}: kaynak kareler klibin hedefiyle aynı değil")
    video, no = klip.name.split("_")
    boz, varsayilan = {"internet": (internet, 77), "dusuk": (dusuk, 143)}[bozma]
    if tohum is None:
        tohum = varsayilan
    lr, ayar = boz(tam, np.random.default_rng([tohum, int(video[1:]), int(no)]))
    ayar.update(x=x, y=y, saniye=a["saniye"])
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr[:, y:y+128, x:x+128].copy())
        (p / "hr.npy").symlink_to((klip / "hr.npy").resolve())
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)


def _is(v):
    klip, hedef, ham, bozma = v
    yol = ham / f"{klip.name.split('_')[0]}.webm"
    boy = _bilgi(yol)[0]
    cevir(klip, hedef, lambda z: _oku(yol, boy, z), bozma=bozma)
    return hedef.name


def _isler(kokler, cikti, ham, bozma):
    for kok in kokler:
        for klip in sorted(kok.glob("*/v*_*")):
            hedef = cikti / klip.parent.name / klip.name
            if not hedef.exists():
                yield klip, hedef, ham, bozma


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bozma", choices=("internet", "dusuk"), default="internet")
    p.add_argument("--klip", type=Path, nargs="+", default=[Path("veri/klip")])
    p.add_argument("--ham", type=Path, default=Path("veri/ham"))
    p.add_argument("--cikti", type=Path)
    p.add_argument("--surec", type=int, default=min(4, os.cpu_count()))
    a = p.parse_args()
    cikti = a.cikti or Path(f"veri/klip-{a.bozma}")
    isler = list(_isler(a.klip, cikti, a.ham, a.bozma))
    with ProcessPoolExecutor(a.surec) as havuz:
        for i, ad in enumerate(havuz.map(_is, isler), 1):
            if i % 32 == 0 or i == len(isler):
                print(f"{i}/{len(isler)} {ad}", flush=True)
