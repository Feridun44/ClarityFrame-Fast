"""Hareket telafili yüksek frekans farkı."""
import cv2
import numpy as np

from .metrics import _detay


def _gri(kareler):
    return [cv2.cvtColor(k, cv2.COLOR_RGB2GRAY) for k in kareler]


def gecerli_ciftler(kareler) -> list[bool]:
    """Ardışık çiftlerden sahne kesmesi olmayanlar. Orijinalden bir kez hesaplanır."""
    g = _gri(kareler)
    return [bool(cv2.absdiff(a, b).mean() <= 18) for a, b in zip(g, g[1:])]


def titreme(kareler, gecerli=None) -> float:
    """Geçerli çift yoksa NaN döner."""
    cv2.setNumThreads(1)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gecerli = gecerli_ciftler(kareler) if gecerli is None else gecerli
    griler = _gri(kareler)
    detaylar = [_detay(g) for g in griler]
    h, w = griler[0].shape
    y, x = np.indices((h, w), dtype=np.float32)
    fark = enerji = 0.
    for i, uygun in enumerate(gecerli):
        if not uygun:
            continue
        a, b, da, db = griler[i], griler[i+1], detaylar[i], detaylar[i+1]
        if np.array_equal(a, b):
            enerji += np.abs(da).sum(dtype=np.float64)
            continue
        # Önceki karenin koordinatlarına güncel kareyi örnekle.
        akis = dis.calc(a, b, None)
        mx, my = x + akis[..., 0], y + akis[..., 1]
        ic = (mx >= 0) & (mx <= w-1) & (my >= 0) & (my <= h-1)
        hizali = cv2.remap(db, mx, my, cv2.INTER_LINEAR)
        fark += np.abs(da - hizali)[ic].sum(dtype=np.float64)
        enerji += (np.abs(da) + np.abs(hizali))[ic].sum(dtype=np.float64)/2
    return float(fark / enerji) if enerji else float("nan")
