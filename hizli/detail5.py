"""Detail 5. Frozen Detail 4 plus three locally weighted luminance experts."""
import torch
from torch import nn
import torch.nn.functional as F

from hizli.detail4 import Detail4
from hizli.model import Artik


class Expert(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1), nn.LeakyReLU(.1),
            Artik(width), Artik(width), nn.Conv2d(width, 9, 3, padding=1), nn.PixelShuffle(3))
        nn.init.zeros_(self.body[-2].weight)
        nn.init.zeros_(self.body[-2].bias)

    def forward(self, features):
        # A complete 3x3 phase average suppresses checkerboard patterns on flat fields.
        z = self.body(features).tanh()
        return .045 * F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)


class Detail5(Detail4):
    domains = ('face', 'scene', 'sign')

    def __init__(self, *, expert_width=40, **base):
        super().__init__(**base)
        self.mimari.update(expert_width=expert_width)
        self.experts = nn.ModuleDict({k: Expert(self.kanal + 3, expert_width) for k in self.domains})
        self.router = nn.Sequential(
            nn.Conv2d(self.kanal+3, 32, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(32, 3, 1))

    def logits(self, features):
        return F.avg_pool2d(self.router(features), 7, 1, 3, count_include_pad=False)

    def mix(self, features, base):
        logits = self.logits(features)
        weights = F.interpolate(logits.softmax(1), scale_factor=3, mode='bilinear', align_corners=False)
        y = base
        for i, name in enumerate(self.domains):
            y = y + weights[:, i:i+1] * self.experts[name](features)
        return y

    def adim(self, x, akis, durum=None):
        y, state = super().adim(x, akis, durum)
        return self.mix(torch.cat((x,state),1), y), state
