"""python -m hizli.internet_clips: her klibe aynı hedefle internet bozmalı ikinci bir girdi üretir."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hizli.degrade import internet
from hizli.prepare_clips import _bilgi, _oku


def cevir(klip, hedef, oku, tohum=77):
    """`oku(saniye)` klibin tam karelerini verir. `hr.npy` eski klibe bağlantıdır."""
    a = json.loads((klip / "ayar.json").read_text())
    x, y = a["x"], a["y"]
    tam = oku(a["saniye"])
    if not np.array_equal(tam[:, 3*y:3*y+384, 3*x:3*x+384], np.load(klip / "hr.npy", mmap_mode="r")):
        raise ValueError(f"{klip}: kaynak kareler klibin hedefiyle aynı değil")
    video, no = klip.name.split("_")
    lr, ayar = internet(tam, np.random.default_rng([tohum, int(video[1:]), int(no)]))
    ayar.update(x=x, y=y, saniye=a["saniye"])
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr[:, y:y+128, x:x+128].copy())
        (p / "hr.npy").symlink_to((klip / "hr.npy").resolve())
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)


def _is(v):
    klip, hedef, ham = v
    yol = ham / f"{klip.name.split('_')[0]}.webm"
    boy = _bilgi(yol)[0]
    cevir(klip, hedef, lambda z: _oku(yol, boy, z))
    return hedef.name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", type=Path, default=Path("veri/klip"))
    p.add_argument("--ham", type=Path, default=Path("veri/ham"))
    p.add_argument("--cikti", type=Path, default=Path("veri/klip-internet"))
    p.add_argument("--surec", type=int, default=min(4, os.cpu_count()))
    a = p.parse_args()
    isler = [(k, a.cikti / k.parent.name / k.name, a.ham) for k in sorted(a.klip.glob("*/v*_*"))]
    isler = [i for i in isler if not i[1].exists()]
    with ProcessPoolExecutor(a.surec) as havuz:
        for i, ad in enumerate(havuz.map(_is, isler), 1):
            if i % 32 == 0 or i == len(isler):
                print(f"{i}/{len(isler)} {ad}", flush=True)
