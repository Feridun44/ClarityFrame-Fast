"""Hareket doğrultusunda sınırlı, tek geçişli bulanıklık düzeltmesi."""
import cv2
import numpy as np

from hizli.akis import KESME, akis_bul


def yumusaklik(gri, eksen):
    """Keskin dokuda ikinci fark büyük, yayılmış bir kenarda küçüktür."""
    egim = np.diff(gri, axis=eksen)
    toplam = np.abs(egim).sum()
    if toplam < 1:
        return 0.
    oran = np.abs(np.diff(egim, axis=eksen)).sum() / toplam
    return float(np.clip((.95 - oran) / .35, 0., 1.))


def duzelt(kare, onceki, akis):
    """Yalnız hizalanabilen, hareketli ve yumuşak kenarları düzelt."""
    if onceki is None or np.all(akis == KESME):
        return kare
    h, w = kare.shape[:2]
    dx, dy = akis[..., 0], akis[..., 1]
    hiz = cv2.magnitude(dx, dy)
    if hiz.max() <= 2:
        return kare
    gri = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY).astype(np.float32)
    yatay, dikey = yumusaklik(gri, 1), yumusaklik(gri, 0)
    if not (yatay or dikey):
        return kare
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)[:, None]
    xx, yy = x + dx, y + dy
    hizali = cv2.remap(onceki, xx, yy, cv2.INTER_LINEAR)
    fark = cv2.absdiff(kare, hizali).max(axis=2).astype(np.float32)
    guven = np.clip(1 - fark / 24, 0, 1) * np.clip((hiz - 2) / 3, 0, 1)
    guven *= (xx >= 0) & (xx <= w-1) & (yy >= 0) & (yy <= h-1)
    # Hareket büyüdükçe örnekleme yarıçapını en fazla iki piksele çıkar.
    oran = np.minimum(.30, 2 / np.maximum(hiz, 1))
    u, v = dx * oran, dy * oran
    guven *= (x >= abs(u)) & (x <= w-1-abs(u)) & (y >= abs(v)) & (y <= h-1-abs(v))
    guven *= (yatay*dx*dx + dikey*dy*dy) / np.maximum(hiz*hiz, 1.)
    sol = cv2.remap(gri, x-u, y-v, cv2.INTER_LINEAR)
    sag = cv2.remap(gri, x+u, y+v, cv2.INTER_LINEAR)
    # İki yandaki eğimler aynı işarette olmalı. Düz alanlar, gürültü ve
    # keskin basamak kenarları yeni bir parlak/koyu halka üretmemeli.
    egim = np.minimum(abs(gri-sol), abs(sag-gri))
    maske = ((gri-sol) * (sag-gri) > 0) * np.clip((egim-1) / 4, 0, 1)
    delta = np.clip(.55 * (gri - .5*(sol+sag)), -6, 6) * guven * maske
    # Luminans farkını renk kanallarına eşit uygula, doygunlukta kırpma.
    delta = np.rint(delta).astype(np.int16)
    delta = np.clip(delta, -kare.min(2).astype(np.int16), 255-kare.max(2))
    return (kare + delta[..., None]).astype(np.uint8)


def hareketli(ciftler):
    """Mevcut akışı hem düzeltmede hem ağda kullan. Çıktı geri beslenmez."""
    onceki = None
    for kare, hazir in ciftler:
        akis = akis_bul(kare, onceki) if hazir is None else hazir
        yield duzelt(kare, onceki, akis), akis
        onceki = kare
