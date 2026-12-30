"""Review the five clips where the experimental selector changes the result."""
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from hizli.v2_report import PAGE,png
from hizli.v2_f8 import ROOT,GUARD,samples


def create(dst):
    rows = json.loads((ROOT/'selection.json').read_text())
    ref = json.loads((ROOT/'metrics.json').read_text())['rows']
    frames = {}
    images = []
    for key,item in rows.items():
        if item['mode']!='half':
            continue
        _,_,_,target = samples(key)
        previous = np.load(GUARD/f'{key}.npz')['out']
        half = np.load(ROOT/f'{key}.blend.npz')['half']
        diff = item['ssim']-ref[key]['previous']['ssim']
        sets = {'Korumalı V2':previous,'Otomatik':half,'Hedef':target,
                'Fark ×8':np.clip(np.abs(half.astype('f')-previous)*8,0,255).astype('uint8')}
        k,g = key.split('-')
        title = dict(real='Gerçek hareket',mixed='Bölgesel',clean='Normal',blur='Yoğun')[g]
        frames[f'V{k} · {title} · {diff:+.6f}'] = [{n:list(map(png,v)) for n,v in sets.items()},{}]
        images.append(np.hstack([previous[6],half[6],target[6]]))
    page = PAGE[:PAGE.index('<p>Hedef')]+'''<div id=maps hidden></div>
<p>24 kesitten yalnızca bu beşinde maskeli yarım güç seçildi. Diğer 19 kesit korumalı V2 ile aynı.
Listede otomatik seçimin SSIM farkı gösteriliyor. Fark sütunu değişimi sekiz kat büyütür.</p>'''+PAGE[PAGE.index('<details>'):]
    page = page.replace("['Mevcut','V2','Hedef']","['Korumalı V2','Otomatik','Hedef']").replace('Yerel karşılaştırma','Otomatik seçim')
    # Preserve the complete attribution list for the six sources in the experiment.
    source = (dst/'Karsilastirma/real.html').read_text()
    credits = source.split('<ul>',1)[1].split('</ul>',1)[0]
    (dst/'secim.html').write_text(page.replace('CREDITS',credits).replace('DATASET',json.dumps(frames,ensure_ascii=False)))
    cv.imwrite(str(dst/'secim.png'),np.vstack(images))


if __name__=='__main__':
    create(Path(sys.argv[1]))
