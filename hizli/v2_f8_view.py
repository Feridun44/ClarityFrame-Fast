"""Offline synchronized viewer for the protection experiment."""
import html
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from hizli.v2_report import PAGE, png
from hizli.v2_f8 import samples, ROOT, GUARD
from hizli.v2_guard_data import TEST


def create(dst,kind):
    db = {}
    for path in ('veri/kaynaklar.json','veri/ham4k/kaynaklar.json'):
        db.update(json.loads(Path(path).read_text()))
    credits,images,records = [],[],{}
    for k in TEST:
        v = db[f'v{k:02}.webm']
        url = html.escape(v['url'].split('?')[0])
        label = html.escape(' · '.join(str(v[x]) for x in ('baslik','sahip','lisans')))
        credits.append(f'<li><a href="{url}">V{k}</a> {label}</li>')
        key = f'{k}-{kind}'
        low,base,before,hr = samples(key)
        with np.load(GUARD/f'{key}.npz') as a:
            before = a['out']
            mask = np.uint8(a['mask'].astype('f')*255)
        with np.load(ROOT/f'{key}.npz') as a:
            raw,out = a['raw'],a['guard']
        with np.load(ROOT/f'{key}.blend.npz') as f:
            half,extra = f['half'],f['extra']
        sets = {'Maksimum Kalite':base,'Korumalı V2':before,'Faz 8':raw,
                'Maskeli Faz 8':out,'Maskeli yarım güç':half,'V2 + sınırlı doku':extra,'Maske':mask,'Hedef':hr}
        images.append(np.hstack([before[6],raw[6],out[6],hr[6]]))
        records['V'+str(k)] = [{name:list(map(png,seq)) for name,seq in sets.items()},{}]
    page = PAGE[:PAGE.index('<h2>7. kare')]+'<div id=maps hidden></div>'+PAGE[PAGE.index('<details>'):]
    page = page.replace("['Mevcut','V2','Hedef']","['Korumalı V2','Faz 8','Maskeli Faz 8']")
    page = page[:page.index('<p>Hedef')]+'''<p>Siyah bölgelerde Maksimum Kalite pikselleri korunur.
Beyaz bölgeler maskeli modellerde düzeltmeye açıktır. Gri tonlar kısmi düzeltmedir.
Yarım güç, Faz 8 tabanının ve üretken çıktısının ortalamasıdır. Her sütunda hedefi veya temel sürümü ayrıca seçebilirsin. Kareler 384 × 384 px.</p>'''+page[page.index('<details>'):]
    title = dict(mixed='Hareketli bölgeye ek pozlama',real='Gerçek hareket',blur='Ek pozlama',clean='Normal')[kind]
    page = page.replace('Yerel karşılaştırma','Faz 8 · '+title)
    (dst/f'{kind}.html').write_text(page.replace('CREDITS',''.join(credits)).replace('DATASET',json.dumps(records,ensure_ascii=False)))
    cv.imwrite(str(dst/f'{kind}.png'),np.vstack(images))


if __name__=='__main__':
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True)
    for kind in ('mixed','real','clean','blur'):
        create(dst,kind)
