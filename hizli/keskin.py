"""Bitmiş RGB kare için yerel parlaklık keskinleştirmesi."""

import cv2
import numpy as np


def keskinlestir(kare_uint8, guc):
    """Düz bölgelerde ve sert kenarlarda kazancı azalt, yerel sınırları koru."""
    if guc == 0:
        return kare_uint8
    tablo = np.interp(np.arange(256), [0, 16, 42, 80, 180, 255], [0, 0, 1, 1, .15, .1])
    tablo = np.rint(tablo * guc * 64).clip(0, 255).astype(np.uint8)
    gri = cv2.cvtColor(kare_uint8, cv2.COLOR_RGB2GRAY)
    alt = cv2.erode(gri, None)
    ust = cv2.dilate(gri, None)
    kazanc = cv2.LUT(cv2.subtract(ust, alt), tablo)
    yumusak = cv2.GaussianBlur(gri, (5, 5), 1.1)
    # Aynı farkı üç kanala uygula. İki yönü ayrı tutarak uint8'de kal.
    arti = cv2.subtract(gri, yumusak)
    eksi = cv2.subtract(yumusak, gri)
    cv2.multiply(arti, kazanc, arti, scale=1/64)
    cv2.multiply(eksi, kazanc, eksi, scale=1/64)
    cv2.min(arti, cv2.subtract(ust, gri, ust), arti)
    cv2.min(eksi, cv2.subtract(gri, alt, alt), eksi)
    fark = cv2.cvtColor(arti, cv2.COLOR_GRAY2RGB)
    sonuc = cv2.add(kare_uint8, fark)
    cv2.cvtColor(eksi, cv2.COLOR_GRAY2RGB, fark)
    return cv2.subtract(sonuc, fark, sonuc)
