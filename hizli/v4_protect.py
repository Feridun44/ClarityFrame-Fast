"""Keep people and text out of generated detail (experimental).

A generative pass can turn a face into another person and letters into other shapes. Colour and structure
always come from the faithful image. Generated fine detail is added only to background, and only when the
detector is trustworthy: in a shot with people, a frame where they are not clearly found gets none at all.
Detection must run on the faithful frames, never on the generated ones (see v4_detect.swift).
"""
import cv2
import numpy as np

from hizli.v4_carry import SIGMA, low
from hizli.v4_region import agreement

PERSON = .15    # segmentation value that already counts as a person
MARGIN = .04    # safety margin around people and text, as a share of the frame height
FADE = 6        # frames over which generated detail returns after an uncertain frame


def _fill(mask, box, grow_x, grow_y):
    height, width = mask.shape
    x, y, w, h = box[:4]
    left, right = (x - grow_x * w) * width, (x + w + grow_x * w) * width
    top, bottom = (y - grow_y * h) * height, (y + h + grow_y * h) * height
    mask[max(0, int(top)):max(0, int(np.ceil(bottom))), max(0, int(left)):max(0, int(np.ceil(right)))] = 1


def certain(people, faces):
    """Per frame: is it known where the people are? A shot without any person is always certain."""
    area = np.array([float((p >= PERSON).mean()) for p in people])
    seen = np.array([len(f) > 0 for f in faces])
    if not seen.any() and area.max(initial=0) < .01:
        return np.ones(len(area), bool)
    usual = np.median(area[area >= .01]) if (area >= .01).any() else 1.
    return seen & (area >= .6 * usual)


def strength(known, fade=FADE):
    """0..1 per frame: zero wherever people are not located, rising slowly with distance from there."""
    lost = np.flatnonzero(~np.asarray(known))
    if not len(lost):
        return np.ones(len(known), np.float32)
    distance = np.abs(np.arange(len(known))[:, None] - lost).min(1)
    return np.clip(distance / fade, 0, 1).astype(np.float32)


def background(people, faces, texts, shape):
    """One map per frame of one shot, 1 where generated detail is allowed. ``people`` are 0..1 maps."""
    height, width = shape[:2]
    margin = max(1, round(MARGIN * height))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    held = []
    for person, face, text in zip(people, faces, texts):
        mask = (cv2.resize(person.astype(np.float32), (width, height)) >= PERSON).astype(np.uint8)
        for box in face:
            _fill(mask, box, .8, 1.)   # hair, ears and neck
        for box in text:
            _fill(mask, box, .05, .5)
        held.append(cv2.dilate(mask, kernel))
    power, result = strength(certain(people, faces)), []
    for i in range(len(held)):
        # A neighbour's mask also counts, so one missed limb or word does not open a hole.
        near = np.max(held[max(0, i - 2):i + 3], 0).astype(np.float32)
        soft = np.maximum(near, cv2.GaussianBlur(cv2.dilate(near, kernel), (0, 0), margin / 2))
        result.append((1 - soft) * power[i])
    return result


def blend(faithful, generated, allowed, sigma=SIGMA):
    """Faithful frame plus generated fine detail where it is allowed and has the same structure."""
    if faithful.shape != generated.shape or allowed.shape != faithful.shape[:2]:
        raise ValueError("frames and mask must have the same size")
    if not allowed.any():
        return faithful.copy()
    weight = (allowed * agreement(generated, faithful))[..., None]
    own = faithful.astype(np.float32)
    change = generated.astype(np.float32) - low(generated, sigma) - (own - low(own, sigma))
    return np.clip(own + weight * change + .5, 0, 255).astype(np.uint8)
