"""Doğal 4K pencerelerden 3× eğitim ve doğrulama çiftleri."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np

from . import degrade
from .doku_klip import dokulu_sec
from .prepare_clips import BOYUT, KARE, kirpim_sec

ORAN_ESIK = .36
DETAY_ESIK = .5


def gercek_4k(gri):
    """1,5 kat küçültme kaybının 3 kat kayba oranı ve ilk kayıp."""
    gri = gri.astype(np.float32, copy=False)
    h, w = gri.shape

    def kayip(k):
        ufak = cv2.resize(gri, (round(w/k), round(h/k)), interpolation=cv2.INTER_AREA)
        geri = cv2.resize(ufak, (w, h), interpolation=cv2.INTER_CUBIC)
        return float(cv2.absdiff(gri, geri).mean())

    detay, toplam = kayip(1.5), kayip(3)
    return (detay / toplam if toplam > 1e-6 else 0.), detay


def _bilgi(yol):
    veri = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate:format=duration", "-of", "json", str(yol)]))
    s = veri["streams"][0]
    fps = Fraction(s["avg_frame_rate"] if s["avg_frame_rate"] != "0/0" else s["r_frame_rate"])
    son = max(0, float(veri["format"]["duration"]) - (KARE + 1) / fps)
    return (s["width"], s["height"]), son


def _is(gorev):
    yol, hedef, zaman, boy, pencere, i = gorev
    rng = np.random.default_rng([42, crc32(yol.stem.encode()), i])
    w, h = (min(n, m, ust)//6*6 for n, m, ust in zip(boy, pencere, (1920, 1080)))
    # Çift konum, 4:2:0 renk örneklerini kaydırmaz.
    sol, ust = (2 * int(rng.integers((n-m)//2 + 1)) for n, m in zip(boy, (w, h)))
    raw = degrade.ffmpeg([
        "-ss", str(zaman), "-noautorotate", "-i", str(yol), "-map", "0:v:0",
        "-frames:v", str(KARE), "-fps_mode", "passthrough",
        "-vf", f"crop={w}:{h}:{sol}:{ust},scale=in_color_matrix=bt709", "-pix_fmt", "rgb24", "-f", "rawvideo"])
    hr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(hr) != KARE:
        return f"atlandı {hedef.name}: {len(hr)} kare"
    sec = dokulu_sec if rng.random() < .7 else kirpim_sec
    neden = "uygun bölge yok"
    for _ in range(4):
        konum = sec(hr[KARE//2], rng)
        if konum is None:
            continue
        y, x = konum
        parca = hr[:, 3*y:3*y+384, 3*x:3*x+384]
        oran, detay = gercek_4k(cv2.cvtColor(parca[KARE//2], cv2.COLOR_RGB2GRAY))
        if oran >= ORAN_ESIK and detay >= DETAY_ESIK:
            break
        neden = f"oran {oran:.3f}, ayrıntı {detay:.3f}"
    else:
        return f"atlandı {hedef.name}: {neden}"
    boz = degrade.internet if rng.random() < .7 else degrade.boz
    lr, ayar = boz(hr, rng)
    ayar.update(x=x, y=y, saniye=zaman, pencere=[sol, ust, w, h], oran=oran, detay=detay)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr[:, y:y+128, x:x+128].copy())
        np.save(p / "hr.npy", parca.copy())
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)
    return hedef.name


def hazirla(ham, cikti, dogrulama, adet=16, surec=2, sinir=8, *, en_az=2000, pencere=(960, 540)):
    """Sınır GB. İnternet bozmasının ara kopyaları için pencereyi küçük tut."""
    if min(pencere) < 384 or min(adet, surec) < 1:
        raise ValueError("Pencere en az 384×384, adet ve süreç pozitif olmalı")
    yollar = [p for p in sorted(ham.iterdir()) if p.is_file() and "_" not in p.stem
              and p.suffix.lower() in (".webm", ".mp4", ".mov")]
    adlar = {p.stem for p in yollar}
    if not yollar or set(dogrulama) - adlar or len(adlar) != len(yollar):
        raise ValueError("Eksik veya aynı adlı kaynak")
    egitim, kontrol = cikti / "egitim", cikti / "dogrulama"
    for grup in (egitim, kontrol):
        for p in grup.glob("*_*"):
            ad = p.name.rsplit("_", 1)[0]
            if ad in adlar and (ad in dogrulama) != (grup == kontrol):
                raise ValueError(f"Ayrım değişti: {ad}")

    isler = []
    for yol in yollar:
        grup = kontrol if yol.stem in dogrulama else egitim
        toplam = min(adet, 8) if grup == kontrol else adet
        boy, son = _bilgi(yol)
        if min(boy) < max(en_az, 384):
            print(f"atlandı {yol.name}: kısa kenar {min(boy)} px")
            continue
        for i in range(toplam):
            hedef = grup / f"{yol.stem}_{i:03}"
            if not hedef.exists():
                zaman = son * (.05 + .9 * i / max(1, toplam - 1))
                isler.append((yol, hedef, zaman, boy, pencere, i))
    mevcut = sum(p.stat().st_size for p in cikti.rglob("*") if p.is_file())
    if mevcut + BOYUT * len(isler) > sinir * 1e9:
        raise ValueError(f"Klipler {sinir} GB sınırını aşar")
    if surec == 1:
        for is_ in isler:
            print(_is(is_), flush=True)
    elif isler:
        with ProcessPoolExecutor(surec) as havuz:
            for sonuc in havuz.map(_is, isler):
                print(sonuc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ham", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--dogrulama", nargs="+", required=True)
    p.add_argument("--adet", type=int, default=16)
    p.add_argument("--surec", type=int, default=2)
    p.add_argument("--sinir", type=float, default=8)
    hazirla(**vars(p.parse_args()))
