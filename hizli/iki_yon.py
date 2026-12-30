"""python -m hizli.iki_yon --adim TOPLAM --cikti YOL: geçmiş ve gelecek karelere bakan modeli eğitir."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hizli.akis import KESME, akis_bul
from hizli.dataset import Diziler
from hizli.model import AkisliAg, hizala
from hizli.train_akisli import egit


class IkiYonluAg(AkisliAg):
    """Önce sondan başa bir durum taşır, sonra ileri geçişte her kareye onu da verir."""

    def __init__(self, kanal: int = 64, blok: int = 10, ince: int = 8):
        super().__init__(kanal, blok, ince)
        self.geri = copy.deepcopy(self.govde)
        self.govde[0] = nn.Conv2d(3 + 2 * kanal, kanal, 3, padding=1)

    def forward(self, lr, akis):
        """`akis` (n, t, 4, h, w): ilk iki kanal önceki kareye, son ikisi sonraki kareye."""
        n, t, _, h, w = lr.shape
        sifir = lr.new_zeros(n, self.kanal, h, w)
        gelecek, d = [None] * t, sifir
        for i in reversed(range(t)):
            gelecek[i] = d = self.geri(torch.cat((lr[:, i], hizala(d, akis[:, i, 2:])), 1))
        d, y = sifir, []
        for i in range(t):
            d = self.govde(torch.cat((lr[:, i], hizala(d, akis[:, i, :2]), gelecek[i]), 1))
            y.append(self.son(lr[:, i], d))
        return torch.stack(y, 1)


def baslat(yol):
    """`yol`daki tek yönlü modelden başlar. Gelecek bilgisi etkisiz başlar: ilk çıktı eski modelinkidir."""
    d = torch.load(yol, map_location="cpu", weights_only=True)
    net, eski = IkiYonluAg(**d["mimari"]), d["model"]
    k = net.kanal
    giris = torch.cat((eski["govde.0.weight"], torch.zeros(k, k, 3, 3)), 1)
    geri = {f"geri.{a.removeprefix('govde.')}": v for a, v in eski.items() if a.startswith("govde.")}
    net.load_state_dict(eski | geri | {"govde.0.weight": giris})
    return net


def frekans_kaybi(a, b):
    """Ortalama piksel hatasının bastırdığı ince ayrıntıyı frekans uzayında da ister."""
    return torch.fft.rfft2((a - b).float(), norm="ortho").abs().mean()


def kayip(y, hr):
    return ((y - hr).square() + 1e-6).sqrt().mean() + .1 * frekans_kaybi(y, hr)


class IkiYonluDiziler(Diziler):
    """Sonraki kareye akışı da verir. Disk yemesin diye her seçimde klibin tam karesinden hesaplar."""

    def _kirpim(self):
        lr, hr, akis = self.sec()[1]
        b = self.boy
        t = self.rng.integers(len(lr) - self.kare + 1)
        y, x = (self.rng.integers(s - b + 1) for s in lr.shape[1:3])
        z = slice(t, t + self.kare)
        k = np.asarray(lr[z])
        ileri = np.stack([akis_bul(a, s) for a, s in zip(k, [*k[1:], None])])
        a = np.concatenate((akis[z], ileri), -1).astype("float32")[:, y:y + b, x:x + b]
        return k[:, y:y + b, x:x + b], hr[z, 3 * y:3 * (y + b), 3 * x:3 * (x + b)], a

    def yigin(self, n: int):
        diziler = []
        for _ in range(n):
            p, q, a = self._kirpim()
            if self.rng.random() < 0.5:
                p, q, a = p[:, :, ::-1], q[:, :, ::-1], a[:, :, ::-1] * np.float32([-1, 1, -1, 1])
            a[0, ..., :2] = a[-1, ..., 2:] = KESME
            diziler.append((p.astype("float32") / 255, q.astype("float32") / 255, a))
        return tuple(torch.from_numpy(np.stack(v).transpose(0, 1, 4, 2, 3).copy()) for v in zip(*diziler))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adim", type=int, required=True)
    p.add_argument("--dur", type=int)
    p.add_argument("--cikti", required=True)
    p.add_argument("--basla", default="models/hizli.pt")
    p.add_argument("--hiz", type=float, default=1e-4)
    p.add_argument("--kare", type=int, default=10)
    p.add_argument("--yigin", type=int, default=4)
    p.add_argument("--veri", nargs="+", required=True)
    p.add_argument("--oran", nargs="+", type=float)
    a = p.parse_args()
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    egit(IkiYonluDiziler(a.veri, 0, a.kare, oran=a.oran), a.cikti, a.adim, a.dur, yigin=a.yigin, hiz=a.hiz,
         net=baslat(a.basla), kayip_bul=kayip, ara=1000)
