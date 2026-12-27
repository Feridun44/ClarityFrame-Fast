"""python -m hizli.infer girdi.mp4 cikti.mp4 --model YOL"""

import argparse
import json
import math
import os
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path
from queue import Queue

import numpy as np
import torch
import torch.nn.functional as F

from engine import model_filter, model_input, model_output, probe, resized
from hizli.akis import akis_bul
from hizli.model import AkisliAg, HizliAg
from hizli.motor import akit, kur


def akislar(yol):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,avg_frame_rate,color_space:stream_disposition=attached_pic", "-of", "json", str(yol)]))["streams"]


def yukle(yol, cihaz):
    d = torch.load(yol, map_location="cpu", weights_only=True)
    if d.get("version") in (5, 6, 7):
        from hizli.detail5 import Detail5
        net = Detail5(**d["mimari"])
        net.detail_version = d["version"]
    elif d.get("version") == 4:
        from hizli.detail4 import Detail4
        net = Detail4(**d["mimari"])
    else:
        net = AkisliAg(**d["mimari"]) if "mimari" in d else HizliAg()
    net.load_state_dict(d["model"])
    net.gecmis = (None, None)
    tip = torch.float16 if cihaz == "mps" else torch.float32
    return net.eval().to(cihaz, tip, memory_format=torch.channels_last), tip


SIGMA = 3.  # 1080p ve 4K çıkışta keskinleştirme yarıçapı.


def keskinlestir(y, sigma, guc):
    """Parlaklığın bulanıktan farkını üç kanala ekler. y: (1, 3, h, w), 0-1 arası."""
    r = math.ceil(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.softmax(-.5 * (t / sigma).square(), 0).to(y.device, y.dtype)
    gri = (y * y.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    b = F.conv2d(F.pad(gri, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    b = F.conv2d(F.pad(b, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1))
    return y + guc * (gri - b)


def sekiz_bit(y, keskin=None):
    """(1, 3, h, w) çıktıyı isteğe bağlı keskinleştirip (h, w, 3) uint8 yapar."""
    if keskin:
        y = keskinlestir(y.clamp(0, 1), *keskin)
    return (y[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous()


@torch.inference_mode()
def buyut(net, tip, kare, cihaz, keskin=None):
    """Akışlı ağ geçmişi `net.gecmis` içinde tutar: her video için yeniden `yukle`.

    `keskin`: (sigma, güç). Yalnız çıktıyı etkiler, taşınan geçmişe girmez.
    """
    x = torch.from_numpy(kare).to(cihaz).permute(2, 0, 1)[None].to(tip) / 255
    x = x.contiguous(memory_format=torch.channels_last)
    if isinstance(net, AkisliAg):
        onceki, durum = net.gecmis
        akis = torch.from_numpy(akis_bul(kare, onceki)).to(cihaz).permute(2, 0, 1)[None]
        y, durum = net.adim(x, akis, durum)
        net.gecmis = kare, durum
    else:
        y = net(x)
    if keskin:
        y = keskinlestir(y.clamp(0, 1), *keskin)
    y = y[0]
    return (y.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def calistir(girdi, cikti, model, cihaz="mps", crf=16, keskin=0., doku=False, cip=True, detail8=None, uhd=False):
    """`keskin` 0-1: görünümü sertleştirir. İndirilen videolarda orijinale benzerliği düşürdüğü için kapalıdır."""
    if (uhd and not detail8) or (detail8 and not doku):
        raise ValueError("Detay 8 için --detay, 4K için --detay8 gerekli")
    if doku:
        from collections import deque
        from hizli.detay import detay
        original = deque()
        crf = min(crf, 14)
    if not 0 <= keskin <= 1:
        raise ValueError("keskin 0 ile 1 arasında olmalı")
    girdi, cikti = Path(girdi), Path(cikti)
    if cikti.exists():
        raise FileExistsError(cikti)
    p = probe(girdi)
    s = akislar(girdi)
    video = next(x for x in s if x["codec_type"] == "video" and not x["disposition"]["attached_pic"])
    ses = next((x for x in s if x["codec_type"] == "audio"), None)
    hiz = video["avg_frame_rate"]
    renk = "" if video.get("color_space", "unknown") != "unknown" else "in_color_matrix=bt709:"
    w, h = model_input(p["width"], p["height"])
    son = model_output(p["width"], p["height"])
    zoom = 3
    if detail8:
        from hizli.detail8 import Detail8, render
        son = resized(p["width"], p["height"], 2160 if uhd else 1080)
        if uhd and min(w, h) < 720:
            zoom = 6
    kucult = "" if son == (zoom * w, zoom * h) else f"{son[0]}:{son[1]}:"  # Model her zaman 3 kat büyütür.
    # Çıkış sonradan küçültülüyorsa sigma da o oranda büyür.
    keskin = (SIGMA * 3 * h / son[1], keskin) if keskin else None
    net, tip = yukle(model, cihaz)
    if detail8:
        if getattr(net, "detail_version", None) != 7:
            raise ValueError("Detay 8, Detay 7 tabanını gerektirir")
        extra = Detail8()
        extra.load_state_dict(torch.load(detail8, map_location="cpu", weights_only=True))
        extra.eval().to(cihaz, tip)
    gecici = cikti.with_name(f".{cikti.stem}.{os.getpid()}.mp4")
    oku = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", str(girdi), "-map", "0:V:0",
        "-vf", model_filter(p["width"], p["height"], w, h, renk), "-fps_mode", "cfr",
        "-r", hiz, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    kopya = ses and ses["codec_name"] in ("aac", "mp3", "ac3", "opus")
    tags = (",setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
            if doku and getattr(net, "detail_version", None) == 7 else "")
    yaz = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{zoom * w}x{zoom * h}", "-r", hiz, "-i", "-", "-i", str(girdi), "-map", "0:v", "-map", "1:a:0?",
        "-vf", f"scale={kucult}out_color_matrix=bt709:out_range=tv:flags={'area+' if kucult else ''}accurate_rnd+full_chroma_int,"
               f"format=yuv420p{tags}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-color_primaries", "bt709",
        "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "copy" if kopya else "aac",
        "-movflags", "+faststart", str(gecici)], stdin=subprocess.PIPE)
    giren, cikan, hatalar = Queue(4), Queue(4), []

    def okuyucu():
        try:
            while len(b := oku.stdout.read(w * h * 3)) == w * h * 3:
                giren.put(np.frombuffer(b, "uint8").reshape(h, w, 3).copy())
        finally:
            giren.put(None)

    def kareler():
        while (k := giren.get()) is not None:
            if doku:
                original.append(k)
            yield k

    def yazici():
        while (k := cikan.get()) is not None:
            if not hatalar:
                try:
                    yaz.stdin.write(k.tobytes())
                except Exception as e:
                    hatalar.append(e)

    isler = [threading.Thread(target=f, daemon=True) for f in (okuyucu, yazici)]
    for t in isler:
        t.start()
    n, t0 = 0, time.time()
    try:
        motor = kur(net, h, w, p["duration"] * float(Fraction(hiz)), cihaz) if doku and cip else None
        sonuclar = (akit(net, tip, kareler(), cihaz, keskin, motor) if motor
                    else (buyut(net, tip, k, cihaz, keskin) for k in kareler()))
        if detail8:
            def pairs(results):
                for raw in results:
                    source = original.popleft()
                    yield source, detay(source, raw)
            sonuclar = render(extra, pairs(sonuclar), cihaz, zoom == 6)
        for sonuc in sonuclar:
            if hatalar:
                raise hatalar[0]
            cikan.put(detay(original.popleft(), sonuc) if doku and not detail8 else sonuc)
            n += 1
            if n % 10 == 0:  # Uygulama ilerlemeyi bu satırdan okur.
                print(f"sure={n / float(Fraction(hiz)):.3f}", flush=True)
        cikan.put(None)
        isler[1].join()
        yaz.stdin.close()
        if yaz.wait() or oku.wait() or hatalar or not n:
            raise RuntimeError("Video işlenemedi")
        os.link(gecici, cikti)  # Var olan dosyanın üstüne yazmaz.
    finally:
        for proc in (oku, yaz):
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        oku.stdout.close()
        gecici.unlink(missing_ok=True)
    sure = time.time() - t0
    print(f"{n} kare, {sure:.1f} sn, {sure / n * 1000:.0f} ms/kare")
    return n, sure


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("girdi")
    a.add_argument("cikti")
    a.add_argument("--model", required=True)
    a.add_argument("--cihaz", default="mps")
    gorunum = a.add_mutually_exclusive_group()
    gorunum.add_argument("--detay", action="store_true")
    gorunum.add_argument("--keskin", type=float, default=0., help="0-1, varsayılan 0 (kapalı)")
    a.add_argument("--cipsiz", action="store_true", help="Neural Engine'i kullanma")
    a.add_argument("--detay8", type=Path, help="Detay 8 ek ağırlıkları")
    a.add_argument("--uhd", action="store_true", help="Detay 8 ile 2160p çıktı")
    a = a.parse_args()
    calistir(a.girdi, a.cikti, a.model, a.cihaz, keskin=a.keskin, doku=a.detay, cip=not a.cipsiz,
             detail8=a.detay8, uhd=a.uhd)
