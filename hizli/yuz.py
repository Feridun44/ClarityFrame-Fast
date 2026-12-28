"""YuNet ile yerel yüz konumu, mevcut parlaklık ayrıntılarına sınırlı destek."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

SHA256 = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'


def bolge(rgb, yuz):
    """Yumuşak geçişle göz çevresi ve saç çizgisinde ayrıntı maskesi."""
    x, y, w, h = map(float, yuz[:4])
    if min(w, h) < 32:
        return None
    a, b = max(0, int(x-.25*w)), max(0, int(y-.55*h))
    c, d = min(rgb.shape[1], int(x+1.25*w)), min(rgb.shape[0], int(y+1.1*h))
    if c <= a or d <= b:
        return None
    alan = np.s_[b:d, a:c]
    parca = rgb[alan]
    gri = cv2.cvtColor(parca, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Zaten net kutularda ve zayıf tespitlerde katkıyı kademeli kapat.
    merkez = gri[max(0, int(y)-b):int(y+h)-b, max(0, int(x)-a):int(x+w)-a]
    if min(merkez.shape) < 16:
        return None
    enerji = np.abs(merkez - cv2.GaussianBlur(merkez, (0, 0), 1)).mean()
    guc = np.clip((1.5 - enerji) / .65, 0., 1.) * np.clip((yuz[14]-.90)/.05, 0., 1.)
    if guc == 0:
        return None
    # Maskeyi küçük hesapla, büyük yüzlerde geçici bellek kullanımını sınırla.
    u = np.linspace(a, c-1, min(c-a, 192), dtype=np.float32)
    v = np.linspace(b, d-1, min(d-b, 192), dtype=np.float32)[:, None]

    def oval(cx, cy, rx, ry):
        r = ((u-cx)/rx)**2 + ((v-cy)/ry)**2
        return np.maximum(1-r, 0)**2

    maske = .25 * oval(x+.5*w, y+.44*h, .68*w, .64*h)
    maske += .85 * oval(x+.5*w, y-.06*h, .72*w, .48*h)
    for i in (4, 6):
        maske += oval(yuz[i], yuz[i+1], .24*w, .16*h)
    maske = cv2.resize(np.minimum(maske, 1), (c-a, d-b))
    yumusak = cv2.GaussianBlur(gri, (0, 0), min(2., max(1., w/120)))
    fark = gri - yumusak
    # Küçük dalgalanmalarda kumlanmayı, sert geçişlerde haleleri sınırlamaya çalış.
    doku = np.clip((np.abs(fark)-1.5)/4, 0, 1)
    katki = np.clip(.65*fark, -5, 5) * doku * maske * guc
    alt = cv2.erode(gri, None) - gri
    ust = cv2.dilate(gri, None) - gri
    return alan, np.rint(np.clip(katki, alt, ust)).astype(np.int16)


def uygula(rgb, yuzler):
    if yuzler is None or not len(yuzler):
        return rgb
    sonuc = rgb.copy()
    for yuz in yuzler:
        aday = bolge(rgb, yuz)
        if aday is None:
            continue
        alan, fark = aday
        parca = rgb[alan]
        fark = np.clip(fark, -parca.min(2).astype(np.int16), 255-parca.max(2))
        # Örtüşen kutularda aynı pikseli tekrar keskinleştirme.
        eski = sonuc[alan][..., 0].astype(np.int16) - parca[..., 0]
        fark = np.where(np.abs(eski) > np.abs(fark), eski, fark)
        sonuc[alan] = parca + fark[..., None]
    return sonuc


class YuzDetay:
    def __init__(self, yol):
        if hashlib.sha256(Path(yol).read_bytes()).hexdigest() != SHA256:
            raise ValueError('YuNet 2023mar dosyası doğrulanamadı')
        self.ag = cv2.FaceDetectorYN.create(str(yol), '', (320, 320), .90, .3, 500)

    def bul(self, rgb):
        h, w = rgb.shape[:2]
        oran = min(1., 640 / max(w, h))
        tw, th = max(1, round(w*oran)), max(1, round(h*oran))
        k = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        k = cv2.copyMakeBorder(k, 0, (-th)%32, 0, (-tw)%32, cv2.BORDER_CONSTANT)
        self.ag.setInputSize((k.shape[1], k.shape[0]))
        _, yuzler = self.ag.detect(cv2.cvtColor(k, cv2.COLOR_RGB2BGR))
        if yuzler is not None:
            yuzler[:, :14:2] *= w/tw
            yuzler[:, 1:14:2] *= h/th
        return yuzler

    def __call__(self, rgb):
        return uygula(rgb, self.bul(rgb))
