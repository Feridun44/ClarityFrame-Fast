"""Eğitimde kullanılan algı kaybı. Son modele girmez."""

import pickle
import types

import torch
import torch.nn.functional as F
from torch import nn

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
