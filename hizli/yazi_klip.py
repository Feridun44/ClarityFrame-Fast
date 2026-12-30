"""python -m hizli.yazi_klip: gerçek kliplerin üstüne hareketli yazı ve simge koyup eğitim çifti üretir.

Zemin ve hareketi gerçek videodan gelir. Yazının doğru hali bilindiği için hedef kusursuzdur.
Girdi, `degrade.internet` ile sitelerin yaptığı gibi küçültülüp sıkıştırılır.
Okunamayacak kadar küçük yazı üretilmez: ağ orada harf uydurmayı öğrenirdi.
"""
import argparse
import json
import os
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from hizli.akis import akis_bul
from hizli.degrade import ffmpeg, internet

BOY = 384
KAT = 2  # Tabela bu kadar büyük çizilip küçültülür, kenarlar yumuşak kalır.
EN_AZ_IZ = .7
SOZLER = """ŞARJ İSTASYONU|ÇIKIŞ|GİRİŞ|DİKKAT|DUR|YAVAŞ|OTOPARK|ECZANE|FIRIN|ÇAĞRI MERKEZİ|AÇIK|KAPALI|İNDİRİM
GÜNEŞ|ÖĞRETMENLER CAD.|ATATÜRK BLV.|ISPARTA|IĞDIR|ŞIRNAK|ÇANKIRI|MUĞLA|Kahvaltı Salonu|Lokanta|Kuaför|Hoş geldiniz
Yeni ürünler|ama bu|sonra gittik|çok güzel oldu|değil mi?|bugün yağmur var|işte böyle|EXIT|STOP|OPEN|SALE|TAXI
HOTEL|PARKING|SPEED LIMIT|COFFEE|Welcome|Fresh bread|No entry|High voltage|Gate|Platform""".replace("\n", "|").split("|")


def _metin(rng):
    p = rng.random()
    if p < .6:
        return str(rng.choice(SOZLER))
    if p < .8:  # Plaka benzeri rastgele dizi.
        harf = "".join(rng.choice(list(string.ascii_uppercase), rng.integers(1, 4)))
        return f"{rng.integers(1, 82):02d} {harf} {rng.integers(10, 9999)}"
    if p < .9:
        return str(rng.choice([f"{rng.integers(1, 200)} km", f"%{rng.integers(5, 95)}",
                               f"{rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}", f"{rng.integers(1, 999)},90 TL"]))
    harfler = list(string.ascii_letters + string.digits + "çğıöşüÇĞİÖŞÜ")
    return "".join(rng.choice(harfler, rng.integers(3, 10)))


def _yazi_maskesi(metin, font, boy):
    """Yazının (h, w) uint8 örtüsü."""
    w, h = round(boy * (len(metin) * .95 + 1)), round(boy * 1.6)
    w, h = w + w % 2, h + h % 2
    with TemporaryDirectory() as t:
        (Path(t) / "m.txt").write_text(metin, encoding="utf8")
        ham = ffmpeg(["-f", "lavfi", "-i", f"color=black:s={w}x{h}", "-vf",
                      f"drawtext=fontfile={font}:textfile={t}/m.txt:expansion=none:fontsize={boy}:fontcolor=white:"
                      "x=(w-text_w)/2:y=(h-text_h)/2", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo"])
    m = np.frombuffer(ham, np.uint8).reshape(h, w)
    dolu = np.flatnonzero(m.max(0) > 16)
    if not len(dolu):
        raise ValueError(f"Yazı çizilemedi: {metin!r} {font}")
    return m[:, max(0, dolu[0] - 4):dolu[-1] + 5]


def _simge_maskesi(rng, boy):
    m = np.zeros((boy, boy), np.uint8)
    n, k = boy, max(2, boy // 10)
    tur = rng.integers(5)
    if tur == 0:  # Ok
        cv2.arrowedLine(m, (n // 8, n // 2), (n * 7 // 8, n // 2), 255, k, cv2.LINE_AA, tipLength=.4)
        m = np.rot90(m, rng.integers(4)).copy()
    elif tur == 1:  # Üçgen uyarı
        cv2.polylines(m, [np.array([[n // 2, n // 8], [n // 10, n * 7 // 8], [n * 9 // 10, n * 7 // 8]])],
                      True, 255, k, cv2.LINE_AA)
        cv2.line(m, (n // 2, n * 2 // 5), (n // 2, n * 13 // 20), 255, k, cv2.LINE_AA)
    elif tur == 2:  # Yasak
        cv2.circle(m, (n // 2, n // 2), n * 2 // 5, 255, k, cv2.LINE_AA)
        cv2.line(m, (n // 4, n // 4), (n * 3 // 4, n * 3 // 4), 255, k, cv2.LINE_AA)
    elif tur == 3:  # Şimşek
        p = np.array([[.58, .08], [.25, .55], [.47, .55], [.4, .92], [.75, .42], [.52, .42]]) * n
        cv2.fillPoly(m, [p.astype(np.int32)], 255, cv2.LINE_AA)
    else:  # Artı
        cv2.line(m, (n // 2, n // 6), (n // 2, n * 5 // 6), 255, 2 * k, cv2.LINE_AA)
        cv2.line(m, (n // 6, n // 2), (n * 5 // 6, n // 2), 255, 2 * k, cv2.LINE_AA)
    return m


def _renkler(rng):
    """Birbirinden ayrılan zemin ve yazı rengi."""
    while True:
        a, b = rng.integers(10, 246, (2, 3))
        if rng.random() < .5:
            b = np.full(3, rng.choice([15, 240]))
        if abs(float((a - b) @ [.299, .587, .114])) > 70:
            return a, b


def tabela(rng, fontlar):
    """(h, w, 4) uint8 RGBA. Yazının yüksekliği hedefte 18-80, girdide 6-27 pikseldir."""
    boy = round(KAT * float(np.exp(rng.uniform(np.log(18), np.log(80)))))
    if rng.random() < .25:
        m = _simge_maskesi(rng, round(boy * 1.3))
    else:
        m = _yazi_maskesi(_metin(rng), rng.choice(fontlar), boy)
    zemin, renk = _renkler(rng)
    if rng.random() < .35:  # Altyazı gibi: levha yok, konturlu yazı.
        kalin = max(3, boy // 12) | 1
        m = np.pad(m, kalin)
        dis = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kalin, kalin)))
        oran = (m / 255.)[..., None]
        return np.dstack((np.rint(renk * oran + zemin * (1 - oran)), dis)).astype(np.uint8)
    m = np.pad(m, max(4, boy // 5))
    oran = (m / 255.)[..., None]
    t = np.rint(renk * oran + zemin * (1 - oran)).astype(np.uint8)
    if rng.random() < .5:
        cv2.rectangle(t, (2, 2), (t.shape[1] - 3, t.shape[0] - 3), renk.tolist(), max(2, boy // 16), cv2.LINE_AA)
    return np.dstack((t, np.full(m.shape, 255, np.uint8)))


def _yol(rng, t, w, h):
    """Her kare için tabelanın dört köşesi, hedef pikselinde."""
    sigan = min(1., .92 * BOY * KAT / w)
    duragan = rng.random() < .35
    bas = rng.uniform(.25, .75, 2) * BOY
    son = bas if duragan else np.clip(bas + rng.normal(0, 90, 2), .15 * BOY, .85 * BOY)
    buyume = 1. if duragan else rng.uniform(.8, 1.25)
    aci = np.deg2rad(0 if duragan else rng.normal(0, 7))
    egim = np.zeros((4, 2)) if duragan else rng.normal(0, .05, (4, 2)) * min(w, h * 3) / KAT
    kose = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / (2 * KAT) * sigan + egim
    c, s = np.cos(aci), np.sin(aci)
    kose = kose @ np.array([[c, s], [-s, c]])

    def an(i):
        u = i / max(1, t - 1)
        return (kose * buyume ** u + bas + (son - bas) * u).astype(np.float32)
    return an


def yerlestir(kareler, rng, fontlar):
    """(t, 384, 384, 3) uint8 karelerin yazılı kopyası."""
    cikti = kareler.copy()
    for _ in range(int(rng.integers(1, 4))):
        im = tabela(rng, fontlar).astype(np.float32)
        im[..., :3] *= im[..., 3:] / 255  # Önceden çarpılmış saydamlık: kenarda renk sızmaz.
        h, w = im.shape[:2]
        an = _yol(rng, len(kareler), w, h)
        isik, sigma = rng.uniform(.6, 1.05), rng.uniform(0, .7)
        pozlama = rng.uniform(.2, .6) if rng.random() < .25 else 0.
        koseler = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        for i in range(len(kareler)):
            anlar = np.linspace(i, i + pozlama, 4) if pozlama else [i]
            kat = np.mean([cv2.warpPerspective(im, cv2.getPerspectiveTransform(koseler, an(z) * KAT),
                                               (BOY * KAT, BOY * KAT), flags=cv2.INTER_LINEAR) for z in anlar], 0)
            kat = cv2.resize(kat, (BOY, BOY), interpolation=cv2.INTER_AREA)
            if sigma > .2:
                kat = cv2.GaussianBlur(kat, (0, 0), sigma)
            y = kat[..., :3] * isik + cikti[i] * (1 - kat[..., 3:] / 255)
            cikti[i] = np.clip(np.rint(y), 0, 255)
    return cikti


def iz(a, b, maske):
    """`maske` içinde iki karenin ince ayrıntısı ne kadar örtüşüyor? 1 aynı, 0 ilgisiz."""
    def ayrinti(k):
        y = cv2.cvtColor(k, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return (y - cv2.GaussianBlur(y, (0, 0), 2))[maske]
    p, q = ayrinti(a), ayrinti(b)
    # Piksel başına yarım tonluk pay: düz bir karenin yuvarlama gürültüsü örtüşme sayılmaz.
    pay = .25 * len(p)
    return float((p * q).sum() / np.sqrt(((p * p).sum() + pay) * ((q * q).sum() + pay)))


def _sikistir(hr, zemin, rng):
    """Yazının izi kalana kadar yeni sıkıştırma ayarı dener. Olmazsa en iyisini verir."""
    maske = [cv2.resize((a != b).any(-1).astype(np.uint8), (BOY // 3,) * 2, interpolation=cv2.INTER_AREA) > 0
             for a, b in zip(hr, zemin)]
    kucuk = [cv2.resize(k, (BOY // 3,) * 2, interpolation=cv2.INTER_AREA) for k in hr]
    en_iyi = None
    for _ in range(8):
        lr, ayar = internet(hr, rng)
        # İlk kareler sıkıştırmada hep bozuktur, geri kalanına bakılır.
        ayar["iz"] = float(np.mean([iz(lr[i], kucuk[i], maske[i]) for i in range(8, len(hr), 4)]))
        if en_iyi is None or ayar["iz"] > en_iyi[1]["iz"]:
            en_iyi = lr, ayar
        if ayar["iz"] >= EN_AZ_IZ:
            break
    return en_iyi


def uret(kaynak, hedef, tohum, fontlar):
    """`kaynak` klibinin hedef karelerinden yazılı bir klip üretir."""
    cv2.setNumThreads(1)
    kaynak, hedef = Path(kaynak), Path(hedef)
    rng = np.random.default_rng(tohum)
    zemin = np.load(kaynak / "hr.npy")
    hr = yerlestir(zemin, rng, fontlar)
    lr, ayar = _sikistir(hr, zemin, rng)
    if ayar["iz"] < EN_AZ_IZ:
        return None  # Okunamayan yazı ağa harf uydurmayı öğretir.
    akis = np.stack([akis_bul(k, o) for k, o in zip(lr, [None, *lr])]).astype("float16")
    ayar.update(kaynak=kaynak.name, bozma="internet", tur="yazi")
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=hedef.parent, prefix=".klip-") as t:
        p = Path(t) / "klip"
        p.mkdir()
        for ad, v in (("lr", lr), ("hr", hr), ("akis", akis)):
            np.save(p / f"{ad}.npy", v)
        (p / "ayar.json").write_text(json.dumps(ayar), encoding="utf8")
        p.rename(hedef)
    return hedef.name


def _is(v):
    return uret(*v)


def isler(klip, cikti, fontlar, adet, tohum=211):
    """Eğitim ve doğrulama ayrı videolardan ve ayrı fontlardan gelir."""
    rng = np.random.default_rng(tohum)
    ayrilan = fontlar[::6]
    for bolum, n, secili in (("egitim", adet, [f for f in fontlar if f not in ayrilan]),
                             ("dogrulama", max(1, adet // 8), ayrilan)):
        yollar = sorted((klip / bolum).glob("v*_*"))
        videolar = sorted({y.name.split("_")[0] for y in yollar})
        for i in range(n):  # Videolara eşit ağırlık.
            aday = [y for y in yollar if y.name.startswith(videolar[i % len(videolar)] + "_")]
            hedef = cikti / bolum / f"{videolar[i % len(videolar)]}_{900 + i}"
            if not hedef.exists():
                yield aday[rng.integers(len(aday))], hedef, [tohum, bolum == "egitim", i], secili


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--klip", type=Path, default=Path("veri/klip"))
    p.add_argument("--cikti", type=Path, default=Path("veri/klip-yazi"))
    p.add_argument("--font", type=Path, required=True, help="Türkçe harfleri olan .ttf dosyalarının klasörü")
    p.add_argument("--adet", type=int, default=96)
    p.add_argument("--surec", type=int, default=min(3, os.cpu_count()))
    a = p.parse_args()
    fontlar = sorted(map(str, a.font.glob("*.ttf")))
    if len(fontlar) < 2:
        p.error("En az iki font gerekli")
    liste = list(isler(a.klip, a.cikti, fontlar, a.adet))
    with ProcessPoolExecutor(a.surec) as havuz:
        elenen = 0
        for i, ad in enumerate(havuz.map(_is, liste), 1):
            elenen += ad is None
            if i % 16 == 0 or i == len(liste):
                print(f"{i}/{len(liste)} elenen={elenen}", flush=True)
