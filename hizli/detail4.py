"""An independent texture head. The frozen temporal state never sees its output."""
import torch
from torch import nn
import torch.nn.functional as F
from hizli.model import AkisliAg, Artik


class Detail4(AkisliAg):
    def __init__(self, *, width=64, depth=4, **base):
        super().__init__(**base)
        self.mimari.update(width=width, depth=depth)
        self.refine = nn.Sequential(
            nn.Conv2d(self.kanal + 3, width, 3, padding=1), nn.LeakyReLU(.1),
            *(Artik(width) for _ in range(depth)), nn.Conv2d(width, 18, 3, padding=1),
            nn.PixelShuffle(3))
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)

    def enhance(self, x, state, y):
        # Modulate existing edges at two scales. No character lookup or OCR replacement.
        coeff = self.refine(torch.cat((x, state), 1)).tanh()
        lum = .299*y[:, :1] + .587*y[:, 1:2] + .114*y[:, 2:]
        near = F.avg_pool2d(lum, 3, 1, 1, count_include_pad=False)
        far = F.avg_pool2d(lum, 7, 1, 3, count_include_pad=False)
        change = coeff[:, :1]*(lum-near) + coeff[:, 1:]*(near-far)
        return y + .55*change.clamp(-.09, .09)

    def adim(self, x, akis, durum=None):
        y, state = super().adim(x, akis, durum)
        return self.enhance(x, state, y), state
