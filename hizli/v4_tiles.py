"""Overlapping tiles for generating one key frame region by region (experimental, see docs/v4-uretken.md)."""
import numpy as np


def starts(size, tile, overlap):
    """Start positions that cover ``size`` with at least ``overlap`` shared pixels between neighbours."""
    if not 0 <= overlap < tile:
        raise ValueError("overlap must be smaller than the tile")
    if size <= tile:
        return [0]
    count = int(np.ceil((size - overlap) / (tile - overlap)))
    return [round(i * (size - tile) / (count - 1)) for i in range(count)]


def split(image, tile, overlap):
    """Return [(y, x, crop)] covering the whole image."""
    height, width = image.shape[:2]
    return [(y, x, image[y:y + tile, x:x + tile])
            for y in starts(height, tile, overlap) for x in starts(width, tile, overlap)]


def ramp(length, before, after, margin, overlap):
    """Weights along one axis: zero in the discarded margin, linear in the overlap, one inside."""
    position = np.arange(length, dtype=np.float32) + .5
    weight = np.ones(length, np.float32)
    span = max(1, overlap - 2 * margin)
    if before:
        weight = np.minimum(weight, np.clip((position - margin) / span, 0, 1))
    if after:
        weight = np.minimum(weight, np.clip((length - position - margin) / span, 0, 1))
    return weight


def merge(tiles, height, width, overlap, margin):
    """Blend [(y, x, crop)] given in output pixels. ``margin`` pixels at shared edges are never used."""
    if 2 * margin >= overlap:
        raise ValueError("margin must leave part of the overlap for blending")
    total = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width, 1), np.float32)
    for y, x, crop in tiles:
        h, w = crop.shape[:2]
        weight = np.outer(ramp(h, y > 0, y + h < height, margin, overlap),
                          ramp(w, x > 0, x + w < width, margin, overlap))[..., None]
        total[y:y + h, x:x + w] += crop.astype(np.float32) * weight
        weights[y:y + h, x:x + w] += weight
    if weights.min() <= 0:
        raise ValueError("tiles leave a gap")
    return np.clip(total / weights + .5, 0, 255).astype(np.uint8)
