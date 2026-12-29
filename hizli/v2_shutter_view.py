"""Local lossless, synchronized side-by-side viewer using V2 credits."""
import html
import json
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.v2_report import PAGE, png
from hizli.v2_shutter_eval import ROOT, OLD, TEST


def create(dst):
    db = {}
    for path in ('veri/kaynaklar.json','veri/ham4k/kaynaklar.json'):
        db.update(json.loads(Path(path).read_text()))
    credits = []
    records = {}
    for k in TEST:
        v = db[f'v{k:02}.webm']
        url = html.escape(v['url'].split('?')[0])
        label = html.escape(' · '.join(str(v[x]) for x in ('baslik','sahip','lisans')))
        credits.append(f'<li><a href="{url}">V{k}</a> {label}</li>')
        for kind in ('blur','clean'):
            key = f'{k}-{kind}'
            a = np.load(OLD/f'{key}.npz')
            old = np.load(OLD/f'{key}.render.npz')['L']
            new = np.load(ROOT/f'{key}.npz')
            sets = {'Mevcut':a['base'],'İlk V2':old,'Pozlama':new['raw'],
                    'İki yön':new['both'],'Pozlama + zaman':new['stable'],'Hedef':a['high'],'Girdi':a['low']}
            frames = {name:list(map(png,seq)) for name,seq in sets.items()}
            records[f'V{k} · '+('Bulanık' if kind=='blur' else 'Normal')] = [frames,{}]
    page = PAGE[:PAGE.index('<h2>7. kare')]+'<div id=maps hidden></div>'+PAGE[PAGE.index('<details>'):]
    page = page.replace("['Mevcut','V2','Hedef']","['İlk V2','İki yön','Hedef']")
    page = page.replace('Fark görünümü mevcut sürümle V2 arasındaki mutlak farkı 8 kat büyütür.',
                        'Pozlama tahmini her 12 karelik kesit boyunca sabit tutulur. Bulanık kesitlere yapay hareket uygulanmıştır.')
    dst.write_text(page.replace('CREDITS',''.join(credits)).replace('DATASET',json.dumps(records,ensure_ascii=False)))


if __name__=='__main__':
    create(Path(sys.argv[1]))
