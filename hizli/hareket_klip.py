"""python -m hizli.hareket_klip: hazır kliplerin hedefinden hareketli ve gürültülü girdi, videolardan yüz klibi üretir."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np

from hizli.degrade import ffmpeg, hareket, internet

KARE = 32


def yaz(hedef, lr, ayar, hr=None, bag=None):
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr)
        if bag:
            (p / "hr.npy").symlink_to(bag.resolve())
        else:
            np.save(p / "hr.npy", hr)
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)


def _boz(v):
    klip, hedef = v
    rng = np.random.default_rng([211, crc32(klip.name.encode()), crc32(klip.parent.parent.name.encode())])
    lr, ayar = hareket(np.load(klip / "hr.npy"), rng)
    yaz(hedef, lr, ayar | dict(kaynak=str(klip)), bag=klip / "hr.npy")


def _yuz(v):
    """1080p videonun ortasından 576 piksellik kare, 384'e küçültülmüş temiz hedef."""
    video, saniye, hedef = v
    rng = np.random.default_rng([223, crc32(hedef.name.encode())])
    raw = ffmpeg(["-ss", str(saniye), "-i", str(video), "-an", "-frames:v", str(KARE), "-vf",
                  "scale=1920:1080:in_color_matrix=bt709", "-pix_fmt", "rgb24", "-f", "rawvideo"])
    k = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)
    if len(k) < KARE:
        return
    x, y = int(rng.integers(480, 1920 - 480 - 576)), int(rng.integers(0, 1080 - 576))
    hr = np.stack([cv2.resize(f[y:y + 576, x:x + 576], (384, 384), interpolation=cv2.INTER_AREA) for f in k])
    lr, ayar = (hareket if rng.random() < .5 else internet)(hr, rng)
    yaz(hedef, lr, ayar | dict(x=x, y=y, saniye=saniye), hr=hr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", type=Path, nargs="+", required=True, help="egitim ve dogrulama içeren klasörler")
    p.add_argument("--en-cok", type=int, default=120, help="klasör başına eğitim klibi")
    p.add_argument("--yuz", type=Path, help="1080p videoların klasörü")
    p.add_argument("--yuz-dogrulama", nargs="*", default=[])
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--surec", type=int, default=4)
    a = p.parse_args()
    bozulacak, yuzler = [], []
    for kok in a.klip:
        for bolum in ("egitim", "dogrulama"):
            k = sorted((kok / bolum).glob("*_*"))
            if bolum == "egitim" and len(k) > a.en_cok:
                k = [k[i] for i in np.linspace(0, len(k) - 1, a.en_cok).astype(int)]
            bozulacak += [(d, a.cikti / "hareket" / bolum / f"{kok.name}-{d.name}") for d in k]
    for v in sorted(a.yuz.glob("*.webm")) if a.yuz else []:
        bolum = "dogrulama" if v.stem in a.yuz_dogrulama else "egitim"
        yuzler += [(v, s, a.cikti / "yuz" / bolum / f"{v.stem}_{i:03}") for i, s in enumerate((4, 9, 15, 23, 32, 43, 56, 68))]
    with ProcessPoolExecutor(a.surec) as h:
        for f, isler in ((_boz, bozulacak), (_yuz, yuzler)):
            isler = [i for i in isler if not i[-1].exists()]
            for _ in h.map(f, isler):
                pass
            print(f.__name__, len(isler), flush=True)
