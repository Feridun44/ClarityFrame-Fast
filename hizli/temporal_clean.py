"""Bounded seven-frame luma cleanup within a single shot."""
from collections import deque
from itertools import islice

import cv2 as cv
import numpy as np

from hizli.akis import akis_bul, KESME


def measure(image):
    y = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    # Estimate grain only on flat areas. Avoid treating fine edges as noise.
    low = cv.GaussianBlur(y, (5, 5), 1)
    flat = cv.dilate(low, None) - cv.erode(low, None) < 5
    residual = np.abs(y - low)[flat]
    noise = float(np.median(residual)) * 1.48 if residual.size > 64 else 0.
    return 0. if noise < 1e-4 else noise


def fuse(center, others, noise):
    h, w = center.shape[:2]
    if min(h, w) < 64:
        return center
    size = (w // 2, h // 2)
    def small(frame):
        return cv.cvtColor(cv.resize(frame, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
    rgb = small(center)
    y = cv.cvtColor(center, cv.COLOR_BGR2GRAY).astype(np.float32)
    grid = np.stack(np.indices(y.shape, dtype=np.float32)[::-1], axis=-1)
    band = y - cv.GaussianBlur(y, (5, 5), 1)
    power = cv.blur(np.abs(band), (5, 5))
    total = np.zeros_like(y)
    weight = np.ones_like(y)
    for frame in others:
        flow = akis_bul(rgb, small(frame))
        if flow[0, 0, 0] == KESME:
            continue
        pos = grid + cv.resize(flow, (w, h)) * (np.array([w,h], np.float32) / size).astype(np.float32)
        aligned = cv.remap(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), pos, None,
                           cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE).astype(np.float32)
        diff = aligned - y
        trust = np.exp(-cv.blur(diff * diff, (5, 5)) / (64 + noise**2))
        trust[(pos[:,:,0]<0)|(pos[:,:,1]<0)|(pos[:,:,0]>w-1)|(pos[:,:,1]>h-1)] = 0
        detail = aligned - cv.GaussianBlur(aligned, (5, 5), 1)
        stronger = np.clip((cv.blur(np.abs(detail), (5, 5))-power-noise)/4, 0, 1)
        smooth = np.clip(noise/4, 0, .75) * np.exp(-power/5)
        total += trust * (stronger * (detail-band) + smooth * diff)
        weight += trust * (stronger + smooth)
    delta = np.clip(total / weight, -5, 5)
    return np.clip(np.rint(center + delta[..., None]), 0, 255).astype(np.uint8)


def clean(images, noise):
    stream = iter(images)
    past = deque(maxlen=3)
    future = deque(islice(stream, 4))
    while future:
        current = future.popleft()
        yield fuse(current, [*past, *future], noise)
        past.append(current)
        future.extend(islice(stream, 1))
