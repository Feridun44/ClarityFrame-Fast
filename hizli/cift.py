"""Bir kare gecikmeli, hareket telafili çift yönlü gürültü azaltma."""
import cv2
import numpy as np

from hizli.akis import KESME, akis_bul


def komsu(kare, diger, gidis, donus):
    """Hizalanan renk farkını hareketin geri dönüş hatasına göre sınırla."""
    h, w = kare.shape[:2]
    x = gidis[..., 0] + np.arange(w, dtype=np.float32)
    y = gidis[..., 1] + np.arange(h, dtype=np.float32)[:, None]
    gecerli = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    hata = gidis + cv2.remap(donus, x, y, cv2.INTER_LINEAR)
    agirlik = np.maximum(0., 1. - np.sum(hata*hata, axis=2)) * gecerli
    fark = cv2.remap(diger, x, y, cv2.INTER_LINEAR).astype(np.float32) - kare
    # Örtülme, parlama ve değişen renklerde komşunun etkisini sıfırla.
    agirlik *= np.maximum(0., 1. - np.max(np.abs(fark), axis=2) / 22.)
    return fark * agirlik[..., None]


def cift_yon(kareler):
    """Akışları ham karelerde bir kez hesapla. Düzeltilen kareyi tekrar filtreleme."""
    it = iter(kareler)
    simdi = next(it, None)
    if simdi is None:
        return
    geri = akis_bul(simdi, None)
    onceki_fark = None
    for sonra in it:
        ileri = akis_bul(simdi, sonra)
        ters = akis_bul(sonra, simdi)
        if np.all(ileri == KESME) or np.all(ters == KESME):
            # Her iki yönde de sahne sınırını koru, ağın belleğini sıfırla.
            ters.fill(KESME)
            gelecek_fark = yeni_fark = None
        else:
            gelecek_fark = komsu(simdi, sonra, ileri, ters)
            yeni_fark = komsu(sonra, simdi, ters, ileri)
        yield duzelt(simdi, onceki_fark, gelecek_fark), geri
        simdi, geri, onceki_fark = sonra, ters, yeni_fark
    yield duzelt(simdi, onceki_fark, None), geri


def guc(kare):
    """Düz ve bulanık alanlarda gereksiz yumuşatmayı sınırla."""
    gri = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY)
    # Yüksek frekans ölçümü için çift yönlü ikinci fark; düşük dokulu
    # 8x8 bloklardan gürültü düzeyini yaklaşık kestir.
    h, w = (n // 8 * 8 for n in gri.shape)
    if min(h, w) < 8:
        return 0.
    d = np.array([1, -2, 1], np.float32)
    tepki = cv2.sepFilter2D(gri[:h, :w], cv2.CV_32F, d, d)
    blok = np.abs(tepki).reshape(h//8, 8, w//8, 8).mean((1, 3))
    sigma = np.percentile(blok, 20) / (6 * np.sqrt(2 / np.pi))
    return float(np.clip((sigma - 1.5) / 1.5, 0., 1.))


def duzelt(kare, onceki, gelecek):
    if onceki is None and gelecek is None:
        return kare
    agirlik = .25 * guc(kare)
    if not agirlik:
        return kare
    sonuc = kare.astype(np.float32)
    for fark in (onceki, gelecek):
        if fark is not None:
            sonuc += agirlik * fark
    return np.clip(np.rint(sonuc), 0, 255).astype(np.uint8)
