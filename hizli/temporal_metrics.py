"""Hareket telafili yüksek frekans farkı."""
import cv2
import numpy as np

from .metrics import _detay


def titreme(kareler) -> float:
    cv2.setNumThreads(1)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    onceki = None
    fark = enerji = 0.
    for kare in kareler:
        gri = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY)
        detay = _detay(gri)
        if onceki is None:
            y, x = np.indices(gri.shape, dtype=np.float32)
        elif cv2.absdiff(onceki, gri).mean() <= 18 and not np.array_equal(onceki, gri):
            # Önceki karenin koordinatlarına güncel kareyi örnekle.
            akis = dis.calc(onceki, gri, None)
            mx, my = x + akis[..., 0], y + akis[..., 1]
            h, w = gri.shape
            gecerli = (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
            hizali = cv2.remap(detay, mx, my, cv2.INTER_LINEAR)
            fark += np.abs(eski - hizali)[gecerli].sum(dtype=np.float64)
            enerji += (np.abs(eski) + np.abs(hizali))[gecerli].sum(dtype=np.float64)/2
        elif np.array_equal(onceki, gri):
            enerji += np.abs(detay).sum(dtype=np.float64)
        onceki, eski = gri, detay
    return float(fark / enerji) if enerji else 0.
