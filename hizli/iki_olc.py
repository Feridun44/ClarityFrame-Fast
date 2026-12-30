"""python -m hizli.iki_olc --model A.pt B.pt --veri KLASOR...: modelleri aynı doğrulama kliplerinde kıyaslar."""
import argparse
from pathlib import Path

import numpy as np
import torch

from hizli.akis import akis_bul
from hizli.iki_yon import IkiYonluAg
from hizli.metrics import doku, ssim_y
from hizli.model import AkisliAg
from hizli.temporal_metrics import titreme


def yukle(yol, cihaz):
    d = torch.load(yol, map_location="cpu", weights_only=True)
    iki = any(k.startswith("geri.") for k in d["model"])
    net = (IkiYonluAg if iki else AkisliAg)(**d["mimari"])
    net.load_state_dict(d["model"])
    return net.eval().to(cihaz), iki


@torch.inference_mode()
def uygula(net, iki, lr, cihaz):
    a = np.stack([akis_bul(k, o) for k, o in zip(lr, [None, *lr])])
    if iki:
        a = np.concatenate((a, [akis_bul(k, s) for k, s in zip(lr, [*lr[1:], None])]), -1)
    x, a = (torch.from_numpy(v.transpose(0, 3, 1, 2).astype("float32"))[None].to(cihaz) for v in (lr, a))
    y = net(x / 255, a)[0].clamp(0, 1)
    return (y * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def olc(y, hr):
    s = np.mean([ssim_y(a, b) for a, b in zip(y, hr)])
    mse = np.mean([np.square(a.astype(np.float32) - b).mean() for a, b in zip(y, hr)])
    return s, 10 * np.log10(255**2 / mse), sum(map(doku, y)) / sum(map(doku, hr)), titreme(list(y))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--veri", type=Path, nargs="+", required=True)
    p.add_argument("--en-cok", type=int, default=16)
    p.add_argument("--cihaz", default="mps")
    a = p.parse_args()
    aglar = [(Path(m).stem, *yukle(m, a.cihaz)) for m in a.model]
    print(f"{'veri':22}{'model':16}   ssim    psnr   doku  titreme")
    for kok in a.veri:
        k = sorted(d for d in kok.iterdir() if (d / "lr.npy").exists())
        k = [k[i] for i in np.linspace(0, len(k) - 1, min(a.en_cok, len(k))).astype(int)]
        for ad, net, iki in aglar:
            v = [olc(uygula(net, iki, np.load(d / "lr.npy"), a.cihaz), np.load(d / "hr.npy")) for d in k]
            print(f"{kok.parent.name:22}{ad:16}" + "{:7.4f} {:7.2f} {:6.2f} {:8.3f}".format(*np.nanmean(v, 0)), flush=True)
