"""Karşılaştırma için kare 11. Python, OpenCV ve Pillow gerekir."""

import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

SATIRLAR = [(240, "v20", 797, 589), (360, "v20", 1080, 465),
            (480, "v30", 1445, 754), (720, "v06", 1855, 1178)]


def kare(yol):
    video = cv2.VideoCapture(str(yol), cv2.CAP_FFMPEG,
                             [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    for _ in range(12):
        if not video.grab():
            raise ValueError(yol)
    return video.retrieve()[1]


def kirpim(kok, p, ad, x, y):
    boy = (3840, 2160) if p == 720 else (1920, 1080)
    kaynak = kare(kok / f"sinav5/{ad}-{p}.mp4")
    dogal, keskin = (kare(kok / f"pr/{ad}-{p}-{mod}.mp4") for mod in ("dogal", "keskin"))
    asil = kare(kok / f"sinav5/{ad}-4k.mp4")
    if any(a.shape[:2] != boy[::-1] for a in (dogal, keskin)) or asil.shape[:2] != (2160, 3840):
        raise ValueError(f"Beklenmeyen boyut: {ad}-{p}")
    kaynak = cv2.resize(kaynak, boy, interpolation=cv2.INTER_CUBIC)
    if p != 720:
        asil = cv2.resize(asil, boy, interpolation=cv2.INTER_AREA)
    for a in (kaynak, dogal, keskin, asil):
        yield Image.fromarray(cv2.cvtColor(a[y:y+160, x:x+222], cv2.COLOR_BGR2RGB))


def tablo(kok, yazi, sayi, cikti):
    resim = Image.new("RGB", (2016, 1496), "#101923")
    ciz = ImageDraw.Draw(resim)
    acik, soluk, vurgu = "#f2f6fc", "#b0bfce", "#51e2c2"

    def yaz(x, y, metin, font, boy, renk):
        ciz.text((2*x, 2*y), metin, font=ImageFont.truetype(str(font), boy*2), fill=renk, anchor="mm")

    yaz(43, 30, "Input", yazi, 16, soluk)
    for j, ad in enumerate(("Source (enlarged)", "Natural (default)", "Sharp", "Original")):
        yaz(195+230*j, 29, ad, yazi, 19, vurgu if j == 1 else acik)
    ciz.rectangle((628, 96, 1071, 103), vurgu)
    for i, satir in enumerate(SATIRLAR):
        p = satir[0]
        y = 52 + i*172
        yaz(43, y+70, f"{p}p", sayi, 20, acik)
        yaz(43, y+94, "→ 4K" if p == 720 else "→ 1080p", yazi, 14, soluk)
        for j, kare in enumerate(kirpim(kok, *satir)):
            resim.paste(kare.resize((444, 320), Image.Resampling.NEAREST), (168+460*j, 2*y))
    for kalite in range(96, 84, -1):
        resim.save(cikti, quality=kalite, subsampling=0, optimize=True)
        if cikti.stat().st_size < 900000:
            return
    raise ValueError("Görsel 900 KB sınırını aştı")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for ad in ("kok", "yazi", "sayi", "cikti"):
        p.add_argument(ad, type=Path)
    a = p.parse_args()
    tablo(**vars(a))
