"""RGB klibin tamamına tek bir bozma profili uygula."""
import subprocess

import cv2
import numpy as np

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


def _h264(lr, crf):
    _, h, w, _ = lr.shape
    video = ffmpeg([
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p" if not (w%2 or h%2) else "yuv444p",
        "-colorspace", "bt709", "-c:v", "libx264", "-crf", str(crf),
        "-f", "h264"], memoryview(lr).cast("B"))
    raw = ffmpeg(["-f", "h264", "-i", "-", "-vf", "scale=in_color_matrix=bt709",
                  "-pix_fmt", "rgb24", "-f", "rawvideo"], video)
    return np.frombuffer(raw, np.uint8).reshape(lr.shape)


def boz(kareler: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    cv2.setNumThreads(1)
    t, h, w, c = kareler.shape
    if h % 3 or w % 3 or c != 3 or kareler.dtype != np.uint8:
        raise ValueError("Üçe bölünebilen boyutlarda uint8 RGB gerekli")
    a = ayar_sec(rng)
    lr = np.empty((t, h//3, w//3, 3), np.uint8)
    # OpenCV'nin bikübik ve Lanczos küçültmesi örtüşmeyi süzmez, önce yumuşat.
    sigma = a["sigma"] if a["filtre"] == "area" else max(a["sigma"], 1.0)
    for i, kare in enumerate(kareler):
        if sigma:
            kare = cv2.GaussianBlur(kare, (0, 0), sigma)
        lr[i] = cv2.resize(kare, (w//3, h//3), interpolation=FILTRE[a["filtre"]])
        if a["gurultu"]:
            noise = rng.normal(0, a["gurultu"], lr[i].shape)
            lr[i] = np.clip(np.rint(lr[i] + noise), 0, 255)
    if a["crf"] is not None:
        lr = _h264(lr, a["crf"])
    return lr, a
