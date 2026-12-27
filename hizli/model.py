"""3 kat büyüten küçük ağ. Bikübik tabana eklenecek farkı öğrenir."""

import torch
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


def hizala(durum, akis):
    """`durum`u (n, k, h, w) piksel cinsinden `akis` (n, 2, h, w) kadar örnekler. Kare dışı sıfırdır."""
    h, w = durum.shape[-2:]
    # Yarım duyarlık koordinatlarda kayma yapar, örnekleme hep float32'dir.
    y, x = torch.meshgrid(torch.arange(h, device=durum.device, dtype=torch.float32),
                          torch.arange(w, device=durum.device, dtype=torch.float32), indexing="ij")
    akis = akis.float()
    izgara = torch.stack(((x + akis[:, 0]) * 2 / (w - 1) - 1, (y + akis[:, 1]) * 2 / (h - 1) - 1), -1)
    return F.grid_sample(durum.float(), izgara, align_corners=True).to(durum.dtype)


class Artik(nn.Module):
    def __init__(self, kanal):
        super().__init__()
        self.govde = nn.Sequential(nn.Conv2d(kanal, kanal, 3, padding=1), nn.LeakyReLU(0.1),
                                   nn.Conv2d(kanal, kanal, 3, padding=1))

    def forward(self, x):
        return x + self.govde(x)


class AkisliAg(nn.Module):
    """Önceki karelerin bilgisini akışla hizalanan bir durumda taşır."""

    def __init__(self, kanal: int = 48, blok: int = 8, ince: int = 0):
        """`ince`: çıktı boyutunda çalışan düzeltmenin kanal sayısı. Komşu pikselleri birleştirir,
        PixelShuffle'ın doku eğitiminde bıraktığı 3 piksellik ızgarayı önler."""
        super().__init__()
        self.mimari = dict(kanal=kanal, blok=blok) | (dict(ince=ince) if ince else {})
        self.kanal = kanal
        self.govde = nn.Sequential(nn.Conv2d(3 + kanal, kanal, 3, padding=1), nn.LeakyReLU(0.1),
                                   *(Artik(kanal) for _ in range(blok)))
        self.cikis = nn.Sequential(nn.Conv2d(kanal, 27, 3, padding=1), nn.PixelShuffle(3))
        nn.init.zeros_(self.cikis[0].weight)
        nn.init.zeros_(self.cikis[0].bias)
        if ince:
            self.ince_giris = nn.Sequential(nn.Conv2d(kanal, 9 * ince, 3, padding=1), nn.PixelShuffle(3))
            son = nn.Conv2d(ince, 3, 3, padding=1)
            nn.init.zeros_(son.weight)
            nn.init.zeros_(son.bias)
            self.ince_govde = nn.Sequential(nn.LeakyReLU(0.1), nn.Conv2d(ince + 3, ince, 3, padding=1),
                                            nn.LeakyReLU(0.1), son)

    @property
    def son_katman(self):
        return self.ince_govde[-1] if "ince" in self.mimari else self.cikis[0]

    def adim(self, x, akis, durum=None):
        """Tek kare. (çıktı, yeni durum) döndürür."""
        if durum is None:
            durum = x.new_zeros(len(x), self.kanal, *x.shape[-2:])
        durum = self.govde(torch.cat((x, hizala(durum, akis)), 1))
        return self.son(x, durum), durum

    def son(self, x, durum):
        """Karenin durumundan çıktısı. Sonraki kareyi etkilemez."""
        taban = F.interpolate(x, scale_factor=3, mode="bicubic", align_corners=False)
        y = taban + self.cikis(durum)
        if "ince" in self.mimari:
            y = y + self.ince_govde(torch.cat((self.ince_giris(durum), y), 1))
        return y

    def forward(self, lr, akis):
        """(n, t, 3, h, w) ve (n, t, 2, h, w) alır, (n, t, 3, 3h, 3w) döndürür."""
        durum, y = None, []
        for t in range(lr.shape[1]):
            k, durum = self.adim(lr[:, t], akis[:, t], durum)
            y.append(k)
        return torch.stack(y, 1)
