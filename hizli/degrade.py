"""RGB klibin tamamına tek bir bozma profili uygula."""
import subprocess

import cv2
import numpy as np

from engine import model_filter, resized
from hizli.akis import KESME, akis_bul

FILTRE = {"area": cv2.INTER_AREA, "bikubik": cv2.INTER_CUBIC,
          "lanczos": cv2.INTER_LANCZOS4}


def ayar_sec(rng):
    p = rng.random()
    sinif = "temiz" if p < .25 else "hafif" if p < .8 else "agir"
    return dict(sinif=sinif, filtre=str(rng.choice(list(FILTRE))),
                sigma=0 if p < .25 else rng.uniform(0, 1.5),
                gurultu=0 if p < .25 else rng.uniform(0, 4),
                crf=None if p < .25 else int(rng.integers(18, 28) if p < .8
                                             else rng.integers(28, 36)))


def ffmpeg(args, veri=None):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
           "-filter_threads", "1", *args, "-threads", "1", "pipe:1"]
    return subprocess.run(cmd, input=veri, stdout=subprocess.PIPE, check=True).stdout


def _h264(lr, *kalite, buyut=None):
    _, h, w, _ = lr.shape
    video = ffmpeg([
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p" if not (w%2 or h%2) else "yuv444p",
        "-colorspace", "bt709", "-c:v", "libx264", *map(str, kalite),
        "-f", "h264"], memoryview(lr).cast("B"))
    filtre = "scale=in_color_matrix=bt709"
    if buyut:
        filtre = model_filter(w, h, *buyut, "in_color_matrix=bt709:")
        w, h = buyut
    raw = ffmpeg(["-f", "h264", "-i", "-", "-vf", filtre,
                  "-pix_fmt", "rgb24", "-f", "rawvideo"], video)
    return np.frombuffer(raw, np.uint8).reshape(len(lr), h, w, 3)


def _kucult(kareler, filtre, sigma, boy=None):
    t, h, w, _ = kareler.shape
    w, h = boy or (w//3, h//3)
    lr = np.empty((t, h, w, 3), np.uint8)
    # OpenCV'nin bikübik ve Lanczos küçültmesi örtüşmeyi süzmez, önce yumuşat.
    sigma = sigma if filtre == "area" else max(sigma, 1.0)
    for i, kare in enumerate(kareler):
        if sigma:
            kare = cv2.GaussianBlur(kare, (0, 0), sigma)
        lr[i] = cv2.resize(kare, (w, h), interpolation=FILTRE[filtre])
    return lr


def keskinlestir(kareler, guc, yaricap):
    """Sitelerin küçük sürüme uyguladığı keskinleştirme. Kenarlarda parlak hale bırakır."""
    x = kareler.astype(np.float32)
    yumusak = np.stack([cv2.GaussianBlur(k, (0, 0), yaricap) for k in x])
    return np.clip(np.rint(x + guc * (x - yumusak)), 0, 255).astype(np.uint8)


def internet(kareler, rng):
    """Yükleme sıkıştırması, küçültme, yarısında keskinleştirme, sonra sitenin düşük bit hızlı sıkıştırması."""
    return _site(kareler, rng)


def dusuk(kareler, rng):
    """Düşük çözünürlüklü yayını uygulamadaki gibi model boyuna büyüt."""
    return _site(kareler, rng, int(rng.choice([144, 240, 288], p=[.45, .45, .1])))


def bulandir(kareler, obturator, ornek=9):
    """Hareket bulanıklığı: kareyi akışı boyunca, kare aralığının `obturator` katı kadar ortalar."""
    _, h, w, _ = kareler.shape
    y, x = np.indices((h, w), np.float32)
    cikti = []
    for i, k in enumerate(kareler):
        akis = KESME
        for j in (i + 1, i - 1):  # Son karede veya kesmede önceki kareye bakar.
            if 0 <= j < len(kareler):
                akis = akis_bul(k, kareler[j])
                if akis[0, 0, 0] != KESME:
                    break
        if np.ndim(akis) == 0 or akis[0, 0, 0] == KESME:
            cikti.append(k)
            continue
        akis = cv2.GaussianBlur(akis, (0, 0), 3)
        top = sum(cv2.remap(k, x + s * akis[..., 0], y + s * akis[..., 1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT).astype(np.float32)
                  for s in np.linspace(-obturator / 2, obturator / 2, ornek, dtype=np.float32))
        cikti.append(np.rint(top / ornek).astype(np.uint8))
    return np.stack(cikti)


def hareket(kareler, rng):
    """Telefon çekimi: hareket bulanıklığı ve sensör gürültüsü, ardından site sıkıştırması."""
    cv2.setNumThreads(1)
    obturator, gurultu = float(rng.uniform(.2, 1)), float(rng.uniform(0, 4))
    k = bulandir(kareler, obturator)
    k = np.clip(np.rint(k + rng.normal(0, gurultu, k.shape)), 0, 255).astype(np.uint8)
    # Gürültü ve küçük kırpım çok bit yer: düşük hızda görüntü bloklara dağılıyordu.
    lr, a = _site(k, rng, bpp=(.12, .5))
    return lr, a | dict(sinif="hareket", obturator=obturator, gurultu=gurultu)


def _site(kareler, rng, kisa=None, bpp=None):
    cv2.setNumThreads(1)
    _, h, w, _ = kareler.shape
    boy = resized(w, h, kisa) if kisa else None
    buyut = (w//3, h//3) if kisa else None
    alt, ust = bpp or ((.03, .15) if kisa else (.02, .1))
    a = dict(sinif="dusuk" if kisa else "internet", filtre=str(rng.choice(list(FILTRE))), sigma=rng.uniform(0, .8),
             crf=int(rng.integers(18, 29)), bpp=float(np.exp(rng.uniform(np.log(alt), np.log(ust)))))
    if kisa:
        a["kisa"] = kisa
    lr = _kucult(_h264(kareler, "-preset", "veryfast", "-crf", a["crf"]), a["filtre"], a["sigma"], boy)
    # Ölçülen gerçek bir 360p, orta frekansları 1,4 kat güçlendiriyordu. Bu aralık onu kapsar.
    a["keskin"] = float(rng.uniform(.3, 1.2)) if rng.random() < .5 else 0.
    a["yaricap"] = float(rng.uniform(.7, 1.3))
    if a["keskin"]:
        lr = keskinlestir(lr, a["keskin"], a["yaricap"])
    _, h, w, _ = lr.shape
    # Ham girdi 25 kare/sn sayılır. Kısa klip pahalı ilk karesini uzun video gibi yayamaz:
    # sekiz videoda aynı PSNR için ortalama 1,6 kat bit gerekti.
    hiz = round(1.6 * a["bpp"] * w * h * 25)
    return _h264(lr, "-profile:v", "high444" if w%2 or h%2 else "main", "-b:v", hiz,
                 "-maxrate", 2 * hiz, "-bufsize", 4 * hiz, buyut=buyut), a


def boz(kareler: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    cv2.setNumThreads(1)
    t, h, w, c = kareler.shape
    if h % 3 or w % 3 or c != 3 or kareler.dtype != np.uint8:
        raise ValueError("Üçe bölünebilen boyutlarda uint8 RGB gerekli")
    a = ayar_sec(rng)
    lr = _kucult(kareler, a["filtre"], a["sigma"])
    if a["gurultu"]:
        for kare in lr:
            noise = rng.normal(0, a["gurultu"], kare.shape)
            kare[:] = np.clip(np.rint(kare + noise), 0, 255)
    if a["crf"] is not None:
        lr = _h264(lr, "-crf", a["crf"])
    return lr, a
