"""Offline synchronized viewer for the protection experiment."""
import html
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from hizli.v2_report import PAGE, png
from hizli.v2_guard_eval import samples, ROOT, TEST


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
        with np.load(ROOT/f'{key}.npz') as a:
            out = a['out']
            mask = np.uint8(a['mask'].astype('f')*255)
        sets = {'Maksimum Kalite':base,'Önceki V2':before,'Korumalı V2':out,
                'Maske':mask,'Hedef':hr}
        images.append(np.hstack([base[6],before[6],out[6],cv.cvtColor(mask[6],cv.COLOR_GRAY2BGR),hr[6]]))
        records['V'+str(k)] = [{name:list(map(png,seq)) for name,seq in sets.items()},{}]
    page = PAGE[:PAGE.index('<h2>7. kare')]+'<div id=maps hidden></div>'+PAGE[PAGE.index('<details>'):]
    page = page.replace("['Mevcut','V2','Hedef']","['Önceki V2','Korumalı V2','Maske']")
    page = page[:page.index('<p>Hedef')]+'''<p>Siyah bölgelerde Maksimum Kalite pikselleri korunur.
Beyaz bölgelerde önceki V2 uygulanır. Gri tonlar kısmi düzeltmedir.
Her sütunda hedefi veya temel sürümü ayrıca seçebilirsin. Kareler 384 × 384 px.</p>'''+page[page.index('<details>'):]
    title = dict(mixed='Hareketli bölgeye ek pozlama',real='Gerçek hareket',blur='Ek pozlama',clean='Normal')[kind]
    page = page.replace('Yerel karşılaştırma',title)
    (dst/f'{kind}.html').write_text(page.replace('CREDITS',''.join(credits)).replace('DATASET',json.dumps(records,ensure_ascii=False)))
    cv.imwrite(str(dst/f'{kind}.png'),np.vstack(images))


if __name__=='__main__':
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True)
    for kind in ('mixed','real','clean','blur'):
        create(dst,kind)
