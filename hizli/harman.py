"""İki akışlı modelin EMA ağırlıklarını harmanla."""

import argparse
from pathlib import Path

import torch

from hizli.model import AkisliAg
from hizli.train import kaydet


def baslat(kayit, ince):
    """Eksik ince kolun son katmanı sıfırla başlar."""
    mimari = kayit["mimari"]
    if mimari.get("ince", 0) not in (0, ince):
        raise ValueError("İnce kanal sayıları farklı")
    net = AkisliAg(**(mimari | dict(ince=ince)))
    eksik = net.load_state_dict(kayit["model"], strict=False)
    beklenen = {k for k in net.state_dict() if k.startswith("ince_") and not mimari.get("ince")}
    if eksik.unexpected_keys or set(eksik.missing_keys) != beklenen:
        raise ValueError(f"Uyumsuz model: {eksik}")
    return net


def harman(a, b, oran, cikti):
    if not 0 <= oran <= 1:
        raise ValueError("Oran 0 ile 1 arasında olmalı")
    if cikti.exists():
        raise FileExistsError(cikti)
    ilk, son = [torch.load(yol, map_location="cpu", weights_only=True) for yol in (a, b)]
    ince = son["mimari"].get("ince", 0)
    net = baslat(ilk, ince)
    if net.mimari != son["mimari"]:
        raise ValueError("Mimariler farklı")
    # Eksik kolun içini B'den al, yalnız çıkışı sıfırdan büyüsün.
    if ince and not ilk["mimari"].get("ince"):
        net.load_state_dict({k: v for k, v in son["model"].items() if k.startswith("ince_")}, strict=False)
        torch.nn.init.zeros_(net.son_katman.weight)
        torch.nn.init.zeros_(net.son_katman.bias)
    durum = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(son["model"])
    durum = {k: torch.lerp(v, son["model"][k], oran) for k, v in durum.items()}
    cikti.parent.mkdir(parents=True, exist_ok=True)
    kaydet(cikti, mimari=net.mimari, model=durum)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--oran", type=float, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    harman(**vars(p.parse_args()))
