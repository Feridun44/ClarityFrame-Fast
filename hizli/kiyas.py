"""Aynı kliple seri ve paralel dışa aktarmayı karşılaştırır."""
import argparse
import hashlib
import statistics
import subprocess
import tempfile
from pathlib import Path

from hizli.infer import calistir


def ozet(path):
    # Konteyner bilgileri yerine çözülmüş kareler, zamanlar ve ses örnekleri.
    data = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-map', '0:v:0',
        '-map', '0:a:0?', '-fps_mode', 'passthrough', '-f', 'framehash', '-'])
    return hashlib.sha256(data).hexdigest()


def kiyas(girdi, model, cihaz, tekrar, cip, fp16=False):
    sureler = {False: [], True: []}
    ref = None
    with tempfile.TemporaryDirectory() as klasor:
        hedef = Path(klasor) / 'deneme.mp4'
        for i in range(tekrar):
            for paralel in ((False, True) if i % 2 == 0 else (True, False)):
                print('Paralel' if paralel else 'Seri', flush=True)
                n, sure = calistir(girdi, hedef, model, cihaz, cip=cip, paralel=paralel, fp16=fp16)
                deger = (n, ozet(hedef))
                if ref is not None and deger != ref:
                    raise RuntimeError('Görüntü, ses veya zamanlama değişti. Çıktıları ayrı inceleyin.')
                ref = deger
                sureler[paralel].append(sure)
                hedef.unlink()
    seri, paralel = (statistics.median(sureler[k]) for k in (False, True))
    print(f'{ref[0]} kare, eşleşti. Medyan süreler: seri {seri:.2f} sn, paralel {paralel:.2f} sn.')
    print(f'Hız oranı {seri/paralel:.3f}x, süre değişimi %{100*(paralel/seri-1):+.1f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('girdi', type=Path)
    p.add_argument('--model', default='models/hizli.pt')
    p.add_argument('--cihaz', default='mps')
    p.add_argument('--cipsiz', action='store_true')
    p.add_argument('--tekrar', type=int, choices=range(1, 11), default=3)
    p.add_argument('--fp16', action='store_true')
    a = p.parse_args()
    kiyas(a.girdi, a.model, a.cihaz, a.tekrar, not a.cipsiz, a.fp16)
