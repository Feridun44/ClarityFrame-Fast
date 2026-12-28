"""ClarityFrame'in kayıpsız eğitim kliplerini Diziler için RGB çiftlerine dönüştürür."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np

BOY = 288
KARE = 12
FF = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '1']


def oku(yol, kayit):
    if hashlib.sha256(yol.read_bytes()).hexdigest() != kayit['mp4_sha256']:
        raise ValueError(f'Klip doğrulanamadı: {yol}')
    ham = subprocess.check_output(FF + ['-protocol_whitelist', 'file', '-f', 'mov', '-i', str(yol),
                                        '-an', '-frames:v', str(KARE + 1), '-fps_mode', 'passthrough',
                                        '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'], timeout=45)
    if hashlib.sha256(ham).hexdigest() != kayit['rgb_sha256']:
        raise ValueError(f'RGB verisi değişti: {yol}')
    return np.frombuffer(ham, dtype=np.uint8).reshape(KARE, BOY, BOY, 3)


def sikistir(kareler, crf):
    kod = subprocess.run(FF + ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '96x96', '-r', '30',
                               '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf),
                               '-threads', '1', '-preset', 'veryfast', '-f', 'h264', '-'],
                         input=kareler.tobytes(), capture_output=True, check=True, timeout=45)
    ham = subprocess.check_output(FF + ['-f', 'h264', '-i', '-', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'],
                                  input=kod.stdout, timeout=45)
    return np.frombuffer(ham, dtype=np.uint8).reshape(kareler.shape)


def dusur(hr, profil, tohum):
    """Aynı klip boyunca uzamsal filtre ve sıkıştırma ayarlarını sabit tut."""
    if profil not in range(5):
        raise ValueError('Geçersiz profil')
    rng = np.random.default_rng(tohum)
    if profil in (1, 4):
        hr = [cv2.GaussianBlur(k, (7, 7), 1.45) for k in hr]
    lr = np.stack([cv2.resize(k, (96, 96), interpolation=cv2.INTER_AREA) for k in hr])
    if profil in (2, 4):
        lr = np.clip(np.rint(lr + rng.normal(0, 3, lr.shape)), 0, 255).astype('uint8')
    if profil in (3, 4):
        lr = sikistir(lr, 26 if profil == 3 else 31)
    return lr


def hazirla(kaynak, hedef):
    kayitlar = json.loads((kaynak / 'kaynaklar.json').read_text(encoding='utf-8'))
    kimlikler = set()
    for k in kayitlar:
        kod = k['id']
        if not re.fullmatch('[0-9]+', kod) or kod in kimlikler:
            raise ValueError('Geçersiz veya yinelenen kaynak')
        kimlikler.add(kod)
        hr = oku(kaynak / 'klipler' / f'{kod}.mp4', k)
        lr = dusur(hr, k['profil'], int(kod))
        hedef.mkdir(parents=True, exist_ok=True)
        klasor = hedef / f'commons{kod}_00'
        if klasor.exists():
            if all(np.array_equal(np.load(klasor / f'{ad}.npy', allow_pickle=False), arr)
                   for ad, arr in [('lr', lr), ('hr', hr)]):
                continue
            raise FileExistsError(f'Farklı veri korunuyor: {klasor}')
        with tempfile.TemporaryDirectory(dir=hedef) as dizin:
            alt = Path(dizin) / 'hazir'
            alt.mkdir()
            np.save(alt / 'lr.npy', lr)
            np.save(alt / 'hr.npy', hr)
            (alt / 'kaynak.json').write_text(json.dumps(k, ensure_ascii=False, indent=2), encoding='utf-8')
            alt.rename(klasor)
    return len(kimlikler)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kaynak', type=Path, help='kaynaklar.json ve klipler/ içeren klasör')
    p.add_argument('--hedef', type=Path, default=Path('veri/ek225'))
    a = p.parse_args()
    print(f'{hazirla(a.kaynak, a.hedef)} kaynak doğrulandı. Eğitim dizini: {a.hedef}')
