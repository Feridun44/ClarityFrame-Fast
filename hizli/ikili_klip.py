"""python -m hizli.ikili_klip --liste veri/youtube.json --cikti veri/klip-youtube

Aynı videonun yüksek ve düşük kaliteli sürümlerinden klip çiftleri üretir. Listedeki her kayıt:
{"ad": "y01", "grup": "egitim", "hr": yol, "lr": [yollar]}. Sürümler aynı karede başlamalı.
Klip numarasının yüzler basamağı girdidir: 0 ve sonrası `lr` sürümleri, sonuncusu internet bozması.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from hizli.degrade import internet
from hizli.prepare_clips import KARE, _bilgi, kirpim_sec


def _akit(yol, boy, secim):
    """`secim` kümesindeki kareleri (sıra, kare) olarak sırayla verir."""
    w, h = boy
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "fatal", "-threads", "4", "-i", str(yol), "-map", "0:v:0",
                          "-fps_mode", "passthrough", "-vf",
                          f"scale={w}:{h}:flags=area+accurate_rnd+full_chroma_int:in_color_matrix=bt709",
                          "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    try:
        for i in range(max(secim) + 1):
            ham = p.stdout.read(w * h * 3)
            if len(ham) < w * h * 3:
                raise ValueError(f"{yol}: {i}. karede bitti")
            if i in secim:
                yield i, np.frombuffer(ham, np.uint8).reshape(h, w, 3)
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def _yaz(hedef, lr, hr, ayar):
    """`hr` dizi ise kaydeder, yol ise ona bağlanır."""
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as tmp:
        p = Path(tmp)
        np.save(p / "lr.npy", lr)
        if isinstance(hr, Path):
            (p / "hr.npy").symlink_to(hr.resolve())
        else:
            np.save(p / "hr.npy", hr)
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)


def uret(video, cikti, adet=16, tohum=91):
    kok = Path(cikti) / video["grup"]
    if (kok / f"{video['ad']}_000").exists():
        return
    boy, sure, hiz = _bilgi(video["hr"])
    lr_hiz = _bilgi(video["lr"][0])[2]
    kat = round(hiz / lr_hiz)
    if abs(hiz / lr_hiz - kat) > 0.01:
        raise ValueError(f"{video['ad']}: kare hızları tam kat değil ({hiz}, {lr_hiz})")
    son = int(sure * lr_hiz) - KARE - 2
    baslar = [round(son * (.03 + .94 * i / max(1, adet - 1))) for i in range(adet)]
    kucuk = {b + j for b in baslar for j in range(KARE)}
    lrler = [dict(_akit(y, (boy[0] // 3, boy[1] // 3), kucuk)) for y in video["lr"]]
    akan, hr = _akit(video["hr"], boy, {kat * i for i in kucuk}), {}
    no = int(video["ad"][1:])
    for i, b in enumerate(baslar):
        rng = np.random.default_rng([tohum, no, i])
        # Tam boy kareler çok yer tutar, yalnızca bu klibinkiler bellekte kalır.
        hr = {k: v for k, v in hr.items() if k >= kat * b}
        while kat * (b + KARE - 1) not in hr:
            k, v = next(akan)
            hr[k] = v
        tam = np.stack([hr[kat * (b + j)] for j in range(KARE)])
        konum = kirpim_sec(tam[KARE // 2], rng)
        if konum is None:
            print(f"atlandı {video['ad']} {i}: uygun bölge yok", flush=True)
            continue
        y, x = konum
        hedef = tam[:, 3*y:3*y+384, 3*x:3*x+384]
        sahte, ayar = internet(tam, rng)
        girdiler = [(np.stack([k[b + j] for j in range(KARE)]), dict(sinif="gercek", kaynak=n))
                    for n, k in enumerate(lrler)] + [(sahte, ayar)]
        ilk = None
        for n, (lr, a) in enumerate(girdiler):
            lr = lr[:, y:y+128, x:x+128]
            ref = np.stack([cv2.resize(k, (128, 128), interpolation=cv2.INTER_AREA) for k in hedef])
            if cv2.absdiff(ref, lr.copy()).mean() > 25:
                raise ValueError(f"{video['ad']} {i}: girdi {n} hedefle hizalı değil")
            yol = kok / f"{video['ad']}_{100 * n + i:03}"
            _yaz(yol, lr.copy(), ilk or hedef.copy(), a | dict(x=x, y=y, kare=b))
            ilk = ilk or yol / "hr.npy"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--liste", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=16)
    a = p.parse_args()
    for v in json.loads(a.liste.read_text()):
        uret(v, a.cikti, a.adet if v["grup"] == "egitim" else 8)
        print(v["ad"], "tamam", flush=True)
