"""Restore bounded luminance texture without changing temporal model state."""
import cv2
import numpy as np


def detay(kare, sonuc):
    h, w = kare.shape[:2]
    src = cv2.cvtColor(kare, cv2.COLOR_RGB2GRAY).astype(np.float32)
    y = cv2.cvtColor(sonuc, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low = cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA)
    residual = src - low
    residual -= cv2.GaussianBlur(residual, (5, 5), 1)
    # Avoid noise in flat areas and halos along high contrast edges.
    contrast = cv2.blur(np.abs(src - cv2.GaussianBlur(src, (5, 5), 1)), (3, 3))
    mask = np.clip((contrast - 1) / 4, 0, 1) * (12 / (12 + contrast))
    texture = np.clip(residual, -12, 12) * mask
    size = (y.shape[1], y.shape[0])
    # The trained reconstruction layers now handle edges. Only compensate
    # for residual source information that survived the contrast gate.
    delta = cv2.resize(texture, size, interpolation=cv2.INTER_CUBIC) * .32
    shift = np.rint(delta).astype(np.int16)
    return np.clip(sonuc + shift[:, :, None], 0, 255).astype(np.uint8)
