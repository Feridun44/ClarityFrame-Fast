"""python -m hizli.infer girdi.mp4 cikti.mp4 --model YOL"""

import argparse
from concurrent.futures import ThreadPoolExecutor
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

from engine import model_filter, model_input, model_output, probe
from hizli.akis import akis_bul
from hizli.cift import cift_yon
from hizli.hareket import hareketli
from hizli.model import AkisliAg, HizliAg, hizala
from hizli.motor import akit, kur


def akislar(yol):
    return json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,avg_frame_rate,color_space:stream_disposition=attached_pic", "-of", "json", str(yol)]))["streams"]


def cihaz_tipi(cihaz, fp16=False):
    """GPU açıkça istendiyse CPU'ya sessizce geçme."""
    try:
        aygit = torch.device(cihaz)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Geçersiz cihaz: {cihaz}") from exc
    if aygit.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA bulunamadı. NVIDIA sürücüsünü ve PyTorch CUDA kurulumunu kontrol edin.")
        if aygit.index is not None and not 0 <= aygit.index < torch.cuda.device_count():
            raise ValueError(f"CUDA cihazı bulunamadı: {cihaz}")
        return torch.float16 if fp16 else torch.float32
    if fp16:
        raise ValueError("--fp16 yalnızca CUDA içindir. MPS zaten FP16 kullanıyor.")
    if aygit.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS bulunamadı. --cihaz cpu veya --cihaz cuda seçin.")
        return torch.float16
    if aygit.type == "cpu":
        return torch.float32
    raise ValueError(f"Desteklenmeyen cihaz: {cihaz}")


def yukle(yol, cihaz, fp16=False):
    tip = cihaz_tipi(cihaz, fp16)
    d = torch.load(yol, map_location="cpu", weights_only=True)
    net = AkisliAg(**d["mimari"]) if "mimari" in d else HizliAg()
    net.load_state_dict(d["model"])
    net.gecmis = (None, None)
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
def buyut(net, tip, kare, cihaz, keskin=None, hazir_akis=None):
    """Akışlı ağ geçmişi `net.gecmis` içinde tutar: her video için yeniden `yukle`.

    `keskin`: (sigma, güç). Yalnız çıktıyı etkiler, taşınan geçmişe girmez.
    """
    x = torch.from_numpy(kare).to(cihaz).permute(2, 0, 1)[None].to(tip) / 255
    x = x.contiguous(memory_format=torch.channels_last)
    if isinstance(net, AkisliAg):
        onceki, durum = net.gecmis
        akis = torch.from_numpy(hazir_akis if hazir_akis is not None else akis_bul(kare, onceki)).to(cihaz).permute(2, 0, 1)[None]
        y, durum = net.adim(x, akis, durum)
        net.gecmis = kare, durum
    else:
        y = net(x)
    return sekiz_bit(y, keskin).cpu().numpy()


def akisli_kareler(kareler, paralel):
    """Tek işçiyle en fazla bir kare ileri bakar. Ağın durumu sırayla güncellenir."""
    if not paralel:
        for kare in kareler:
            yield kare, None
        return

    def hazirla(kare, onceki):
        return kare, akis_bul(kare, onceki)

    with ThreadPoolExecutor(max_workers=1) as havuz:
        onceki = bekleyen = None
        for kare in kareler:
            siradaki = havuz.submit(hazirla, kare, onceki)
            if bekleyen is not None:
                yield bekleyen.result()
            onceki, bekleyen = kare, siradaki
        if bekleyen is not None:
            yield bekleyen.result()


@torch.inference_mode()
def onizleme_sonu(net, tip, ciftler, cihaz, keskin):
    """Geçmişi tam işle, yalnız gösterilecek son kareyi büyüt."""
    onceki = durum = None
    for kare, hazir in ciftler:
        if type(net) is AkisliAg:
            x = torch.from_numpy(kare).to(cihaz).permute(2, 0, 1)[None].to(tip) / 255
            x = x.contiguous(memory_format=torch.channels_last)
            akis = torch.from_numpy(hazir if hazir is not None else akis_bul(kare, onceki))
            akis = akis.to(cihaz).permute(2, 0, 1)[None]
            if durum is None:
                durum = x.new_zeros(1, net.kanal, *x.shape[-2:])
            durum = net.govde(torch.cat((x, hizala(durum, akis)), 1))
        onceki = kare
    if onceki is None:
        raise ValueError("Önizleme için kare bulunamadı")
    if durum is None:
        return buyut(net, tip, onceki, cihaz, keskin)
    return sekiz_bit(net.son(x, durum), keskin).cpu().numpy()


def calistir(girdi, cikti, model, cihaz="mps", crf=16, keskin=0., cip=True, paralel=False, onizleme=False, fp16=False,
             cift=False, hedef=None, hareket=False, yuz_modeli=None):
    """`keskin` 0-1: görünümü sertleştirir. İndirilen videolarda orijinale benzerliği düşürdüğü için kapalıdır."""
    if cift and paralel:
        raise ValueError("Çift yönlü akış ve paralel akış birlikte kullanılamaz")
    if hedef is not None and (not onizleme or hedef < 0):
        raise ValueError("Kare hedefi yalnızca önizlemede ve sıfırdan başlayarak kullanılabilir")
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
    kucult = "" if son == (3 * w, 3 * h) else f"{son[0]}:{son[1]}:"  # Model her zaman 3 kat büyütür.
    # Çıkış sonradan küçültülüyorsa sigma da o oranda büyür.
    keskin = (SIGMA * 3 * h / son[1], keskin) if keskin else None
    detay = None
    if yuz_modeli:
        from hizli.yuz import YuzDetay
        detay = YuzDetay(yuz_modeli)
    net, tip = yukle(model, cihaz, fp16)
    cuda = torch.device(cihaz).type == "cuda"
    if cuda:
        torch.cuda.synchronize(cihaz)
        torch.cuda.reset_peak_memory_stats(cihaz)
        print(f"{cihaz} {torch.cuda.get_device_name(cihaz)} {tip}", flush=True)
    gecici = cikti.with_name(f".{cikti.stem}.{os.getpid()}.mp4")
    oku = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", str(girdi), "-map", "0:V:0",
        "-vf", model_filter(p["width"], p["height"], w, h, renk), "-fps_mode", "cfr",
        "-r", hiz, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    kopya = ses and ses["codec_name"] in ("aac", "mp3", "ac3", "opus")
    yaz = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{3 * w}x{3 * h}", "-r", hiz, "-i", "-", "-i", str(girdi), "-map", "0:v", *(["-an"] if onizleme else ["-map", "1:a:0?"]),
        "-vf", f"scale={kucult}out_color_matrix=bt709:out_range=tv:flags={'area+' if kucult else ''}accurate_rnd+full_chroma_int,"
               "format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "0" if onizleme else str(crf), "-color_primaries", "bt709",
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
            yield k

    def yazici():
        while (k := cikan.get()) is not None:
            if not hatalar:
                try:
                    yaz.stdin.write(memoryview(np.ascontiguousarray(k)).cast("B"))
                except Exception as e:
                    hatalar.append(e)

    isler = [threading.Thread(target=f, daemon=True) for f in (okuyucu, yazici)]
    for t in isler:
        t.start()
    n, t0 = 0, time.time()
    try:
        motor = kur(net, h, w, p["duration"] * float(Fraction(hiz)), cihaz) if cip and not onizleme else None
        ciftler = (cift_yon(kareler()) if cift else
                   akisli_kareler(kareler(), paralel and isinstance(net, AkisliAg)))
        if hareket:
            ciftler = hareketli(ciftler)
        if hedef is not None:
            # Gelecek kare yalnız hizalama içindir. FFmpeg borusunu tamamen tüket.
            ciftler = (oge for i, oge in enumerate(ciftler) if i <= hedef)
        if onizleme:
            sonuclar = [onizleme_sonu(net, tip, ciftler, cihaz, keskin)]
        elif motor:
            sonuclar = akit(net, tip, ciftler, cihaz, keskin, motor, cift=True)
        else:
            sonuclar = (buyut(net, tip, k, cihaz, keskin, akis) for k, akis in ciftler)
        for sonuc in sonuclar:
            if hatalar:
                raise hatalar[0]
            cikan.put(detay(sonuc) if detay else sonuc)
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
    if cuda:
        print(f"Tepe GPU belleği (PyTorch): {torch.cuda.max_memory_allocated(cihaz)/2**20:.1f} MiB")
    return n, sure


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("girdi")
    a.add_argument("cikti")
    a.add_argument("--model", required=True)
    a.add_argument("--cihaz", default="mps")
    a.add_argument("--keskin", type=float, default=0., help="0-1, varsayılan 0 (kapalı)")
    a.add_argument("--cipsiz", action="store_true", help="Neural Engine'i kullanma")
    a.add_argument("--paralel", action="store_true", help="Hareket hesabını ayrı iş parçacığında dene")
    a.add_argument("--onizleme", action="store_true", help="Yalnız son kareyi sessiz olarak yaz")
    a.add_argument("--fp16", action="store_true", help="CUDA için deneysel yarım hassasiyet")
    a.add_argument("--cift-yon", action="store_true", help="Önceki ve sonraki kareyle deneysel gürültü azaltma")
    a.add_argument("--hedef", type=int, help="Önizleme klibindeki kare numarası (0 tabanlı)")
    a.add_argument("--hareket", action="store_true", help="Hareket yönündeki bulanıklığı sınırlı azalt")
    a.add_argument("--yuz-modeli", help="İsteğe bağlı yerel YuNet 2023mar ONNX dosyası")
    a = a.parse_args()
    calistir(a.girdi, a.cikti, a.model, a.cihaz, keskin=a.keskin, cip=not a.cipsiz, paralel=a.paralel, onizleme=a.onizleme, fp16=a.fp16,
             cift=a.cift_yon, hedef=a.hedef, hareket=a.hareket, yuz_modeli=a.yuz_modeli)
