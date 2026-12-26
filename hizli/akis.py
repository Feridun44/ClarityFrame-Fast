"""Düşük çözünürlüklü kareler arasında DIS optik akışı."""

import threading

import cv2
import numpy as np

KESME = 1e4  # Kare dışını gösterir: hizalanan durum sıfır olur.
_yerel = threading.local()


def _kesme_mi(a, b, akis):
    """Kareler çok farklıysa ve akış farkı açıklayamıyorsa sahne kesmesidir."""
    fark = cv2.absdiff(a, b).mean()
    if fark <= 18:
        return False
    y, x = np.indices(a.shape, dtype=np.float32)
    hizali = cv2.remap(b, x + akis[..., 0], y + akis[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Ölçülen oran: hızlı harekette en çok 0,54, farklı sahnelerde en az 0,58.
    return cv2.absdiff(a, hizali).mean() > 0.55 * fark


def akis_bul(kare, onceki):
    """Geçerli kareden öncekine (h, w, 2) akış. İlk karede ve sahne kesmesinde KESME."""
    if onceki is not None:
        a, b = (cv2.cvtColor(k, cv2.COLOR_RGB2GRAY) for k in (kare, onceki))
        if not hasattr(_yerel, "dis"):
            _yerel.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        akis = _yerel.dis.calc(a, b, None)
        if not _kesme_mi(a, b, akis):
            return akis
    return np.full((*kare.shape[:2], 2), KESME, np.float32)
