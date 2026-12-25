"""Düşük çözünürlüklü kareler arasında DIS optik akışı."""

import threading

import cv2
import numpy as np

KESME = 1e4  # Kare dışını gösterir: hizalanan durum sıfır olur.
_yerel = threading.local()


def akis_bul(kare, onceki):
    """Geçerli kareden öncekine (h, w, 2) akış. İlk karede ve sahne kesmesinde KESME."""
    if onceki is not None:
        a, b = (cv2.cvtColor(k, cv2.COLOR_RGB2GRAY) for k in (kare, onceki))
        if cv2.absdiff(a, b).mean() <= 18:
            if not hasattr(_yerel, "dis"):
                _yerel.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            return _yerel.dis.calc(a, b, None)
    return np.full((*kare.shape[:2], 2), KESME, np.float32)
