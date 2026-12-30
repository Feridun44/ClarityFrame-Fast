"""Regional structure check for carried key-frame detail (experimental, V4-D1).

A generated key frame may invent a contour that its neighbours do not have. The video-group frame is softer
but steadier, so a key is trusted only where its middle frequencies agree with that frame in edge direction
and are not much stronger than it. No reference or competitor image is involved.
"""
import cv2
import numpy as np

FINE, COARSE = 1.5, 5.   # output pixels: structure visible in both a 360p guide and a 1080p key
WINDOW = 8.              # neighbourhood in which contrast and direction are judged
NOISE = 1.5              # grey levels: weaker structure than this is not evidence for or against
FLASH = 30.              # grey levels: larger overall brightness jumps reject the key


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _describe(gray):
    """Local contrast and doubled-angle edge direction of the middle frequencies, at half size."""
    band = _blur(gray, FINE) - _blur(gray, COARSE)
    band = cv2.resize(band, (max(1, gray.shape[1] // 2), max(1, gray.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    gx, gy = cv2.Sobel(band, cv2.CV_32F, 1, 0, scale=.25), cv2.Sobel(band, cv2.CV_32F, 0, 1, scale=.25)
    s = WINDOW / 2
    return np.sqrt(_blur(band * band, s)), _blur(gx * gx - gy * gy, s), _blur(2 * gx * gy, s), _blur(gx * gx + gy * gy, s)


def agreement(moved, guide):
    """0..1 map: may detail of ``moved`` (a key already aligned to this frame) be used on ``guide``?"""
    a, b = _gray(moved), _gray(guide)
    if abs(float(np.median(a - b))) > FLASH:
        return np.zeros(a.shape, np.float32)
    (ca, xa, ya, ea), (cb, xb, yb, eb) = _describe(a), _describe(b)
    # Contrast: extra strength in the key beyond what sharpening explains is probably invented.
    contrast = np.clip((cb + NOISE) * 2.5 / (ca + NOISE), 0, 1) * np.clip((ca + NOISE) * 2.5 / (cb + NOISE), 0, 1)
    # Direction: cosine of twice the angle, judged only where both images have oriented edges.
    ma, mb = np.hypot(xa, ya), np.hypot(xb, yb)
    cosine = (xa * xb + ya * yb) / (ma * mb + 1e-6)
    sure = (ma / (ea + 1e-6)) * (mb / (eb + 1e-6)) * np.clip(np.minimum(ca, cb) / NOISE, 0, 1)
    direction = 1 - np.sqrt(np.clip(sure, 0, 1)) * (1 - np.clip(cosine, 0, 1))
    return cv2.resize(contrast * direction, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR).clip(0, 1)
