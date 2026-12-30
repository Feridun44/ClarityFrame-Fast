"""Optional guard for already aligned keyframes, before V4's confidence threshold."""
import cv2 as cv
import numpy as np


def phase_guard(moved, guide):
    """Penalize phase conflicts only where both inputs contain visible structure."""
    if (moved.shape != guide.shape or moved.ndim != 3 or moved.shape[2] != 3
            or moved.dtype != np.uint8 or guide.dtype != np.uint8):
        raise ValueError('Expected matching BGR8 frames')

    def band(x):
        luma = cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype(np.float32)
        return cv.GaussianBlur(luma, (0, 0), 1.5) - cv.GaussianBlur(luma, (0, 0), 5.)

    def avg(x):
        return cv.blur(x, (21, 21))

    a, b = band(moved), band(guide)
    aa, bb = avg(a*a), avg(b*b)
    signed = avg(a*b) / np.sqrt(aa * bb + 1e-5)
    reliability = np.clip((np.minimum(aa, bb) - 2.25) / 13.75, 0, 1)
    # Neutral in textureless regions. This factor must multiply existing visibility checks.
    return 1 - reliability * np.clip((.75 - signed) / .75, 0, 1)
