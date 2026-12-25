"""Hazır klip çiftlerinden, videolara eşit ağırlıkla rastgele parçalar seçer."""

from pathlib import Path

import numpy as np
import torch


class Parcalar:
    def __init__(self, kok, tohum: int, boy: int = 64):
        self.boy = boy
        self.rng = np.random.default_rng(tohum)
        self.videolar = {}
        for d in sorted(Path(kok).iterdir()):
            if (d / "lr.npy").exists() and (d / "hr.npy").exists():
                self.videolar.setdefault(d.name.rsplit("_", 1)[0], []).append(
                    [np.load(d / f, mmap_mode="r") for f in ("lr.npy", "hr.npy")])
        if not self.videolar:
            raise ValueError(f"Klip yok: {kok}")
        self.adlar = sorted(self.videolar)

    def sec(self):
        ad = self.adlar[self.rng.integers(len(self.adlar))]
        klipler = self.videolar[ad]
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
