"""Eğitimde kullanılan algı kaybı. Son modele girmez."""

import pickle
import types

import torch
import torch.nn.functional as F
from torch import nn

from hizli.model import hizala

IZINLI = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor"),
          ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
          ("torch", "FloatStorage")}


class _Sinirli(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in IZINLI:
            raise pickle.UnpicklingError(f"İzin verilmeyen tür: {module}.{name}")
        return super().find_class(module, name)


def agirlik_yukle(yol):
    """Eski biçimli PyTorch dosyasını, tensör dışında hiçbir türe izin vermeden okur."""
    modul = types.SimpleNamespace(**{k: getattr(pickle, k) for k in dir(pickle) if k[0] != "_"})
    modul.Unpickler, modul.load, modul.__name__ = _Sinirli, lambda f, **k: _Sinirli(f, **k).load(), "sinirli"
    return torch.load(yol, map_location="cpu", weights_only=False, pickle_module=modul)


class VGGKaybi(nn.Module):
    """VGG16 relu1_2, relu2_2 ve relu3_3 özelliklerinin L1 farkı."""

    def __init__(self, yol):
        super().__init__()
        w = agirlik_yukle(yol)
        layers, giris, no = [], 3, 0
        for v in (64, 64, "M", 128, 128, "M", 256, 256, 256):
            if v == "M":
                layers.append(nn.MaxPool2d(2))
                no += 1
                continue
            conv = nn.Conv2d(giris, v, 3, padding=1)
            conv.load_state_dict({k: w[f"features.{no}.{k}"] for k in ("weight", "bias")})
            layers += [conv, nn.ReLU()]
            giris, no = v, no + 2
        self.bloklar = nn.ModuleList(nn.Sequential(*layers[a:b]) for a, b in ((0, 4), (4, 9), (9, 16)))
        self.register_buffer("ort", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False)

    def ozellik(self, x):
        x = (x - self.ort) / self.std
        return [x := blok(x) for blok in self.bloklar]

    def forward(self, a, b):
        with torch.no_grad():
            hedef = self.ozellik(b)
        return sum(F.l1_loss(p, q) for p, q in zip(self.ozellik(a), hedef))


class Ayirt(nn.Module):
    """Yalnızca eğitimde: parçanın gerçek görünüp görünmediğini bölge bölge puanlar."""

    def __init__(self):
        super().__init__()
        layers, giris = [], 3
        for cikis, adim in ((32, 1), (64, 2), (64, 1), (128, 2), (128, 1)):
            layers += [nn.utils.spectral_norm(nn.Conv2d(giris, cikis, 3, adim, 1)), nn.LeakyReLU(0.2)]
            giris = cikis
        self.govde = nn.Sequential(*layers, nn.Conv2d(giris, 1, 3, padding=1))

    def forward(self, x):
        return self.govde(x * 2 - 1)


class UAyirt(nn.Module):
    """Yalnızca eğitimde: her pikselin gerçek görünüp görünmediğini üç ölçekli U-Net ile puanlar.

    Pikselin 3x3 bloktaki yerini de görür: gerçek görüntüde yerin önemi yoktur, ızgaralı görüntüde vardır.
    """

    def __init__(self, kanal=48, kosullu=False):
        super().__init__()
        def c(a, b, adim=1):
            return nn.Sequential(nn.utils.spectral_norm(nn.Conv2d(a, b, 3, adim, 1, bias=False)),
                                 nn.LeakyReLU(0.2))
        k = kanal
        self.kosullu = kosullu
        if kosullu:
            t = torch.arange(-4, 5, dtype=torch.float32)
            g = torch.softmax(-.5 * (t / 1.2).square(), dim=0)
            self.register_buffer("gauss", torch.outer(g, g).repeat(3, 1, 1, 1))
        self.giris = nn.Sequential(nn.Conv2d(36 if kosullu else 30, k, 3, padding=1), nn.LeakyReLU(0.2))
        self.in1, self.in2, self.in3 = c(k, 2 * k, 2), c(2 * k, 4 * k, 2), c(4 * k, 4 * k, 2)
        self.cik3, self.cik2, self.cik1 = c(4 * k, 4 * k), c(4 * k, 2 * k), c(2 * k, k)
        self.son = nn.Sequential(c(k, k), nn.Conv2d(k, 1, 3, padding=1))

    def forward(self, x, ozellik=False, lr=None):
        def b(v):
            return F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)
        ek = ()
        if self.kosullu:
            if (lr is None or lr.ndim != 4 or lr.shape[1] != 3
                    or x.shape != (len(lr), 3, 3 * lr.shape[2], 3 * lr.shape[3])):
                raise ValueError("Koşullu ayırt edici için eşleşen 3× LR gerekli")
            taban = F.interpolate(lr, scale_factor=3, mode="bicubic", align_corners=False)
            bulan = F.conv2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), self.gauss, groups=3)
            ek = (taban * 2 - 1, (x - bulan) * 4)
        x = x * 2 - 1
        h, w = x.shape[-2:]
        yer = torch.arange(h, device=x.device)[:, None] % 3 * 3 + torch.arange(w, device=x.device) % 3
        a = self.giris(torch.cat((x, *(x * (yer == i) for i in range(9)), *ek), 1))
        b1 = self.in1(a)
        b2 = self.in2(b1)
        b3 = self.in3(b2)
        y = self.cik3(b(b3)) + b2
        y = self.cik2(b(y)) + b1
        puan = self.son(self.cik1(b(y)) + a)
        return (puan, (b1, b2, b3)) if ozellik else puan


def titreme_kaybi(hata, akis, lr=None):
    """Hata (n, t, 3, 3h, 3w) düşük çözünürlüklü akışla (n, t, 2, h, w) taşınınca değişmemeli.

    `lr` (n, t, 3, h, w) verilirse akışın girdiyi açıklayamadığı yerde ceza azalır: orada kıyas yanlış pikselledir.
    """
    a = akis[:, 1:].flatten(0, 1)
    gecerli = (a.abs() < 1000).all(1, keepdim=True).float()
    b = F.interpolate(a, scale_factor=3, mode="bilinear", align_corners=False) * 3
    onceki, simdi = hata[:, :-1].flatten(0, 1), hata[:, 1:].flatten(0, 1)
    # Karenin dışından gelen pikselin önceki değeri yoktur.
    maske = hizala(torch.ones_like(simdi[:, :1]), b) * F.interpolate(gecerli, scale_factor=3)
    if lr is not None:
        # Ölçülen: LR farkı 3 gri seviyenin altındayken akış doğru, 12'nin üstündeyken (piksellerin %5'i) yanlış.
        f = (lr[:, 1:].flatten(0, 1) - hizala(lr[:, :-1].flatten(0, 1), a)).abs().mean(1, keepdim=True)
        f = F.avg_pool2d(f, 3, 1, 1, count_include_pad=False) * 255
        maske = maske * F.interpolate((-(f / 10).square()).exp(), scale_factor=3)
    fark = ((simdi - hizala(onceki, b)).square() + 1e-6).sqrt()
    return (fark * maske).mean()


def izgara_kaybi(hata):
    """Hatanın (n, t, 3, 3h, 3w) 3x3 konumlara göre ortalaması eşit olmalı. Sabit ızgarayı cezalandırır.

    Ayırt edici bu zayıf ama her karede aynı kalan deseni yeterince görmüyor.
    """
    n, t, k, h, w = hata.shape
    faz = F.pixel_unshuffle(hata.flatten(0, 1), 3).view(n, t, k, 9, h // 3, w // 3).mean((1, 4, 5))
    return (faz - faz.mean(-1, keepdim=True)).abs().mean()
