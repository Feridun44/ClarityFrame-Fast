"""Doğrulama kaynağı başına sekiz, eğitim kaynağı başına `--adet` klip."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .degrade import boz, ffmpeg
from .metrics import _detay

LIMIT = 12_000_000_000
KARE = 32
BOYUT = KARE * 3 * (128**2 + 384**2) + 16384


def _bilgi(yol):
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:format=duration",
        "-of", "json", str(yol)]))
    s = data["streams"][0]
    fps = Fraction(s["avg_frame_rate"] if s["avg_frame_rate"] != "0/0"
                   else s["r_frame_rate"])
    w, h = s["width"], s["height"]
    uzun = 6 * round(180 * max(w, h) / min(w, h))
    return ((uzun, 1080) if w >= h else (1080, uzun)), float(data["format"]["duration"]), float(fps)


def _oku(yol, boy, zaman):
    w, h = boy
    raw = ffmpeg(["-ss", str(zaman), "-i", str(yol), "-map", "0:v:0",
                  "-frames:v", str(KARE), "-fps_mode", "passthrough",
                  "-vf", f"scale={w}:{h}:flags=area:in_color_matrix=bt709",
                  "-pix_fmt", "rgb24", "-f", "rawvideo"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def kirpim_sec(kare, rng):
    """Siyah bant içermeyen, dokusu olan kırpımın LR konumu, yoksa None."""
    gri = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY)
    for _ in range(40):
        y, x = (int(rng.integers(n//3 - 127)) for n in gri.shape)
        p = gri[3*y:3*y+384, 3*x:3*x+384]
        bant = max((p.max(1) < 12).sum(), (p.max(0) < 12).sum())
        if bant <= 8 and _detay(p).std() >= 2:
            return y, x
    return None


def _kaydet(hedef, hr, rng, zaman):
    konum = kirpim_sec(hr[KARE//2], rng)
    if konum is None:
        print(f"atlandı {hedef.name}: uygun bölge yok", flush=True)
        return
    y, x = konum
    lr, ayar = boz(hr, rng)
    ayar.update(x=x, y=y, saniye=zaman)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p/"lr.npy", lr[:, y:y+128, x:x+128].copy())
        np.save(p/"hr.npy", hr[:, 3*y:3*y+384, 3*x:3*x+384].copy())
        (p/"ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)


def hazirla(ham, cikti, dogrulama, adet=8, tohum=42):
    yollar = sorted(ham.glob("v[0-9][0-9].webm"))
    if not yollar or set(dogrulama).difference(p.stem for p in yollar):
        raise ValueError("Kaynak veya doğrulama videosu eksik")
    isler = {}
    for yol in yollar:
        grup = "dogrulama" if yol.stem in dogrulama else "egitim"
        toplam = adet if grup == "egitim" else min(adet, 8)
        for i in range(toplam):
            ad = f"{yol.stem}_{i:03}"
            hedef = cikti/grup/ad
            if any(p != hedef for p in cikti.glob(f"*/{ad}")):
                raise ValueError(f"Ayrım değişti: {ad}")
            if not hedef.exists():
                isler.setdefault(yol, []).append((i, hedef, toplam))
    mevcut = sum(p.stat().st_size for p in cikti.rglob("*") if p.is_file())
    if mevcut + BOYUT * sum(map(len, isler.values())) > LIMIT:
        raise ValueError("Klipler 12 GB sınırını aşar")
    for yol, liste in isler.items():
        boy, sure, fps = _bilgi(yol)
        son = max(0, sure - (KARE + 1) / fps)
        for i, hedef, toplam in liste:
            # Baştaki ve sondaki jeneriklerden uzak dur.
            zaman = son * (.05 + .9 * i / max(1, toplam - 1))
            hr = _oku(yol, boy, zaman)
            if len(hr) < KARE and zaman:
                zaman = max(0, zaman - (KARE - len(hr) + 2) / fps)
                hr = _oku(yol, boy, zaman)
            if len(hr) != KARE:
                raise ValueError(f"{yol} {zaman} s: 32 kare okunamadı")
            rng = np.random.default_rng([tohum, int(yol.stem[1:]), i])
            _kaydet(hedef, hr, rng, zaman)
            del hr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ham", type=Path, required=True)
    parser.add_argument("--cikti", type=Path, required=True)
    parser.add_argument("--adet", type=int, default=8)
    parser.add_argument("--dogrulama", nargs="+", required=True)
    hazirla(**vars(parser.parse_args()))
