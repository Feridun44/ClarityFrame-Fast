"""Confidence-gated three-frame restoration and a 2x luminance upsampler."""
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hizli.akis import akis_bul


def align(low, ref, neighbor, other):
    """Only borrow detail where the local motion also explains the colors."""
    if neighbor is None:
        return np.zeros_like(ref, dtype=np.float32)
    flow = akis_bul(low, neighbor)
    if flow[0, 0, 0] >= 1000:
        return np.zeros_like(ref, dtype=np.float32)
    h, w = low.shape[:2]
    flow[..., 0] += np.arange(w, dtype=np.float32)
    flow[..., 1] += np.arange(h, dtype=np.float32)[:, None]
    warped = cv2.remap(neighbor, flow, None, cv2.INTER_LINEAR)
    error = cv2.blur(cv2.absdiff(low, warped).mean(2, dtype=np.float32), (3, 3))
    weight = np.exp(-np.square(error/11))
    weight[(flow[..., 0]<0)|(flow[..., 0]>w-1)|(flow[..., 1]<0)|(flow[..., 1]>h-1)] = 0
    flow[..., 0] -= np.arange(w, dtype=np.float32)
    flow[..., 1] -= np.arange(h, dtype=np.float32)[:, None]
    size = (3*w, 3*h)
    grid = cv2.resize(flow, size)*3
    grid[..., 0] += np.arange(3*w, dtype=np.float32)
    grid[..., 1] += np.arange(3*h, dtype=np.float32)[:, None]
    aligned = cv2.remap(other, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = aligned.astype(np.float32)-ref
    return cv2.resize(weight, size)*diff/(1+(diff/24)**2)


def features(prev, current, future):
    low, ref = current
    a, b = (align(low, ref, *item) for item in (prev, future))
    return np.stack((ref, (a+b)*.5, np.abs(a-b)), axis=0).astype(np.float32)


class Detail8(nn.Module):
    def __init__(self):
        super().__init__()
        self.restore = nn.Sequential(nn.PixelUnshuffle(3), nn.Conv2d(27, 32, 3, padding=1),
            nn.LeakyReLU(.1), nn.Conv2d(32, 32, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(32, 9, 3, padding=1), nn.PixelShuffle(3))
        self.up = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(12, 4, 3, padding=1), nn.PixelShuffle(2))
        for net in (self.restore, self.up):
            nn.init.zeros_(net[-2].weight)
            nn.init.zeros_(net[-2].bias)

    def forward(self, x, upscale=False):
        y = x[:, :1]
        edge = y - F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)
        # Bound corrections near saturated edges and suppress flat-field patterns.
        gate = (F.avg_pool2d(edge.abs(), 5, 1, 2, count_include_pad=False)*60).clamp(0, 1)
        if upscale:
            change = self.up(edge*10)
            gate = F.interpolate(gate, scale_factor=2, mode='bilinear', align_corners=False)
            y = F.interpolate(y, scale_factor=2, mode='bicubic', align_corners=False)
        else:
            change = self.restore(torch.cat((edge, x[:, 1:]), 1)*10)
        return y + gate*.065*change.tanh()


def windows(pairs):
    previous = (None, None)
    it = iter(pairs)
    current = next(it, None)
    while current is not None:
        future = next(it, None)
        low, rgb = current
        center = (low, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        other = (future[0], cv2.cvtColor(future[1], cv2.COLOR_RGB2GRAY)) if future else (None, None)
        yield rgb, features(previous, center, other)
        previous, current = center, future


def protect_texture(source, restored):
    """Recover attenuated local strokes with a bounded, spatially varying gain."""
    def mean(v):
        return F.avg_pool2d(v, 7, 1, 3, count_include_pad=False)
    high = restored - mean(restored)
    before = mean((source - mean(source)).abs())
    after = mean(high.abs())
    gain = ((before-after)/(after+.005) + .04).clamp(0, .35)
    return restored + (high*gain).clamp(-.03, .03)


@torch.inference_mode()
def render(model, pairs, device, upscale):
    dtype = next(model.parameters()).dtype
    for rgb, planes in windows(pairs):
        x = torch.from_numpy(planes).unsqueeze(0).to(device, dtype)/255
        y = protect_texture(x[:, :1], model(x))
        if upscale:
            y = model(y.clamp(0, 1), True)
            rgb = cv2.resize(rgb, (rgb.shape[1]*2, rgb.shape[0]*2), interpolation=cv2.INTER_CUBIC)
        brightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        shift = (y[0, 0].clamp(0, 1)*255).round().short().cpu().numpy()-brightness
        yield np.clip(rgb+shift[..., None], 0, 255).astype('uint8')
