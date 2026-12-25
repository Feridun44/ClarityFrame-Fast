"""3 kat büyüten küçük ağ. Bikübik tabana eklenecek farkı öğrenir."""

import torch.nn.functional as F
from torch import nn


class HizliAg(nn.Module):
    def __init__(self, kanal: int = 32, katman: int = 8):
        super().__init__()
        layers = [nn.Conv2d(3, kanal, 3, padding=1), nn.LeakyReLU(0.1)]
        for _ in range(katman):
            layers += [nn.Conv2d(kanal, kanal, 3, padding=1), nn.LeakyReLU(0.1)]
        son = nn.Conv2d(kanal, 27, 3, padding=1)
        nn.init.zeros_(son.weight)
        nn.init.zeros_(son.bias)
        self.govde = nn.Sequential(*layers, son, nn.PixelShuffle(3))

    def forward(self, x):
        taban = F.interpolate(x, scale_factor=3, mode="bicubic", align_corners=False)
        return taban + self.govde(x)
