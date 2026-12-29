"""Standalone motion comparison, frames and masks from local benchmark only."""
import html
import json
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.v2_report import PAGE, png
from hizli.v2_real import ROOT, TEST


def create(dst,kind):
    real = kind=='real'
    db = {}
    for path in ('veri/kaynaklar.json','veri/ham4k/kaynaklar.json'):
        db.update(json.loads(Path(path).read_text()))
    credits,images,records = [],[],{}
    for k in TEST+((19,) if real else ()):
        v = db[f'v{k:02}.webm']
        url = html.escape(v['url'].split('?')[0])
        label = html.escape(' · '.join(str(v[x]) for x in ('baslik','sahip','lisans')))
        credits.append(f'<li><a href="{url}">V{k}</a> {label}</li>')
        key = f'{k}-{kind}'
        source = ROOT/f'real{k}.npz' if real else Path(f'veri/v2bolge/{key}.npz')
        if kind=='mixed':
            source = ROOT/f'{key}.npz'
        with np.load(source) as a, np.load(ROOT/f'{key}.npz') as out:
            sets = {'Önceki V2':out['old'],'Yerel hareket':out['new'],'Hedef':a['high']}
            images.append(np.hstack([x[6] for x in sets.values()]))
            sets['Girdi'] = a['low']
            sets['Hareket maskesi'] = [cv.applyColorMap(np.uint8(x*255),cv.COLORMAP_VIRIDIS) for x in out['obj']]
            frames = {name:list(map(png,seq)) for name,seq in sets.items()}
            records['V'+str(k)] = [frames,{}]
    page = PAGE[:PAGE.index('<h2>7. kare')]+'<div id=maps hidden></div>'+PAGE[PAGE.index('<details>'):]
    page = page.replace("['Mevcut','V2','Hedef']","['Önceki V2','Yerel hareket','Hedef']")
    page = page.replace('Fark görünümü mevcut sürümle V2 arasındaki mutlak farkı 8 kat büyütür.',
                        'Maskede sarı, kameradan farklı ve tutarlı hareketi gösterir. Maske 128 px.')
    title = dict(mixed='Hareketli daireye ek pozlama',real='Gerçek hareket',blur='Ek pozlama',clean='Eski normal kesitler')[kind]
    page = page.replace('Yerel karşılaştırma',title)
    (dst/f'{kind}.html').write_text(page.replace('CREDITS',''.join(credits)).replace('DATASET',json.dumps(records,ensure_ascii=False)))
    cv.imwrite(str(dst/f'{kind}.png'),np.vstack(images))


if __name__=='__main__':
    create(Path(sys.argv[1]),sys.argv[2])
