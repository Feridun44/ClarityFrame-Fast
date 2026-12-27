"""Hazır HR kırpımlarından temiz 3× çiftler üret."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np

from hizli.degrade import FILTRE, _h264, _kucult


def cevir(klip, hedef):
    if hedef.exists():
        return
    cv2.setNumThreads(1)
    yol = (klip / "hr.npy").resolve(strict=True)
    hr = np.load(yol, mmap_mode="r")
    if hr.shape != (32, 384, 384, 3) or hr.dtype != np.uint8:
        raise ValueError(f"Geçersiz HR: {yol}")
    rng = np.random.default_rng([83, crc32(klip.name.encode())])
    ayar = dict(sinif="temiz4k", filtre=str(rng.choice(list(FILTRE))), sigma=rng.uniform(0, .5),
                crf=None if rng.random() < .2 else int(rng.integers(16, 24)))
    lr = _kucult(hr, ayar["filtre"], ayar["sigma"])
    if ayar["crf"] is not None:
        lr = _h264(lr, "-crf", ayar["crf"])
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr)
        (p / "hr.npy").symlink_to(yol)
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)
    return hedef.name


def hazirla(klip, cikti, surec=3):
    isler = {}
    for kok in klip:
        for grup in ("egitim", "dogrulama"):
            for hr in sorted((kok / grup).glob("*/hr.npy")):
                hedef = cikti / grup / hr.parent.name
                if hedef in isler:
                    raise ValueError(f"Çakışan klip: {hedef}")
                if not hedef.exists():
                    isler[hedef] = hr.parent
    with ProcessPoolExecutor(surec) as havuz:
        for i, ad in enumerate(havuz.map(cevir, isler.values(), isler), 1):
            if i % 32 == 0 or i == len(isler):
                print(f"{i}/{len(isler)} {ad}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", type=Path, nargs="+", required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--surec", type=int, default=3)
    hazirla(**vars(p.parse_args()))
