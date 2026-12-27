"""Hazır klip çiftlerinden, videolara eşit ağırlıkla rastgele parçalar seçer."""

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from hizli.akis import KESME, akis_bul


def klipler(kok):
    """Bir klasördeki veya klasör listesindeki klip klasörleri."""
    return [d for k in (kok if isinstance(kok, (list, tuple)) else [kok]) for d in sorted(Path(k).iterdir())]


class Parcalar:
    def __init__(self, kok, tohum: int, boy: int = 64, dosyalar=("lr.npy", "hr.npy"), oran=None):
        self.boy = boy
        self.rng = np.random.default_rng(tohum)
        self.oran = None
        self.yollar = []
        kokler = kok if isinstance(kok, (list, tuple)) else [kok]
        if oran is not None:
            agirlik = np.asarray(oran, dtype=float)
            if (agirlik.shape != (len(kokler),) or not len(kokler)
                    or not np.isfinite(agirlik).all() or (agirlik <= 0).any()):
                raise ValueError("Her klasör için pozitif, sonlu bir oran gerekli")
            agirlik = agirlik / agirlik.max()
            self.oran = (agirlik / agirlik.sum()).tolist()

        # Oran yoksa aynı adlı videolar eskisi gibi tek havuzda birleşir.
        self.havuzlar = []
        for kaynak in ([kok] if oran is None else kokler):
            videolar = {}
            for d in klipler(kaynak):
                if all((d / f).exists() for f in dosyalar):
                    self.yollar.append(str(d))
                    videolar.setdefault(d.name.rsplit("_", 1)[0], []).append(
                        [np.load(d / f, mmap_mode="r") for f in dosyalar])
            if not videolar:
                raise ValueError(f"Klip yok: {kaynak}")
            self.havuzlar.append((sorted(videolar), videolar))
        self.adlar, self.videolar = self.havuzlar[0]

    def sec(self):
        i = 0 if self.oran is None else self.rng.choice(len(self.oran), p=self.oran)
        adlar, videolar = self.havuzlar[i]
        ad = adlar[self.rng.integers(len(adlar))]
        klipler = videolar[ad]
        return ad, klipler[self.rng.integers(len(klipler))]

    def yigin(self, n: int):
        cift = []
        for _ in range(n):
            lr, hr = self.sec()[1]
            t = self.rng.integers(len(lr))
            y, x = (self.rng.integers(s - self.boy + 1) for s in lr.shape[1:3])
            b = self.boy
            p = lr[t, y:y + b, x:x + b]
            q = hr[t, 3 * y:3 * (y + b), 3 * x:3 * (x + b)]
            if self.rng.random() < 0.5:
                p, q = p[:, ::-1], q[:, ::-1]
            cift.append((p, q))
        return tuple(torch.from_numpy(np.stack(v).transpose(0, 3, 1, 2).astype("float32") / 255)
                     for v in zip(*cift))


def _doku(kirpim):
    """Yalnız orta HR kareyi oku, sert kenarların katkısını sınırla."""
    hr = kirpim[1]
    y = cv2.cvtColor(hr[len(hr) // 2].astype(np.float32), cv2.COLOR_RGB2GRAY) / 255
    fark = cv2.absdiff(y, cv2.GaussianBlur(y, (0, 0), 1.2))
    return np.minimum(fark, 20 / 255).mean()


class Diziler(Parcalar):
    """Ardışık kare dizileri ve akışları. Akışlar klip klasöründe bir kez hesaplanır."""

    def __init__(self, kok, tohum: int, kare: int = 10, boy: int = 64, oran=None, *, aday=1):
        if type(aday) is not int or aday < 1:
            raise ValueError("Aday sayısı pozitif tam sayı olmalı")
        self.aday = aday
        for d in klipler(kok):
            if (d / "lr.npy").exists() and not (d / "akis.npy").exists():
                lr = np.load(d / "lr.npy")
                akis = np.stack([akis_bul(k, o) for k, o in zip(lr, [None, *lr])]).astype("float16")
                with open(d / ".akis.tmp", "wb") as f:
                    np.save(f, akis)
                os.replace(d / ".akis.tmp", d / "akis.npy")
        self.kare = kare
        super().__init__(kok, tohum, boy, ("lr.npy", "hr.npy", "akis.npy"), oran=oran)

    def _kirpim(self):
        # Dilimler mmap üzerinde kalır.
        lr, hr, akis = self.sec()[1]
        b = self.boy
        t = self.rng.integers(len(lr) - self.kare + 1)
        y, x = (self.rng.integers(s - b + 1) for s in lr.shape[1:3])
        z = slice(t, t + self.kare)
        p, a = (v[z, y:y + b, x:x + b] for v in (lr, akis))
        q = hr[z, 3 * y:3 * (y + b), 3 * x:3 * (x + b)]
        return p, q, a

    def yigin(self, n: int):
        """lr (n, t, 3, h, w), hr (n, t, 3, 3h, 3w), akış (n, t, 2, h, w)."""
        diziler = []
        for i in range(n):
            if i == 0 or self.aday == 1:
                p, q, a = self._kirpim()
            else:
                p, q, a = max((self._kirpim() for _ in range(self.aday)), key=_doku)
            a = a.astype("float32")
            if self.rng.random() < 0.5:
                p, q, a = p[:, :, ::-1], q[:, :, ::-1], a[:, :, ::-1] * np.float32([-1, 1])
            a[0] = KESME
            diziler.append((p.astype("float32") / 255, q.astype("float32") / 255, a))
        return tuple(torch.from_numpy(np.stack(v).transpose(0, 1, 4, 2, 3).copy()) for v in zip(*diziler))
