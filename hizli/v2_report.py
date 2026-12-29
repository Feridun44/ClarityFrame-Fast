"""Offline comparison viewer for local benchmark data. No external assets."""
import base64
import html
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from hizli.v2_bench import TEST


def png(a):
    return 'data:image/png;base64,'+base64.b64encode(cv.imencode('.png',a)[1]).decode()


def report(root, dst):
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
            name = f'{k}-{kind}'
            path = root/name
            with np.load(str(path)+'.npz') as data, np.load(str(path)+'.render.npz') as out:
                low = data['low']
                sets = {'Mevcut':data['base'],'V2':out['L'],'Hedef':data['high'],
                        'Zamansal':out['T'],'Girdi':low,
                        'Fark ×8':np.clip(8*np.abs(data['base'].astype('f')-out['L']),0,255).astype('uint8')}
                # Keep each frame independent for lossless pixel inspection.
                frames = {key:list(map(png,seq)) for key,seq in sets.items()}
                for label,method in [('Kübik',cv.INTER_CUBIC),('Lanczos',cv.INTER_LANCZOS4)]:
                    frames[label] = [png(cv.resize(x,(384,384),interpolation=method)) for x in low]
            with np.load(str(path)+'.maps.npz') as maps:
                masks = {}
                for key in ('motion','reference','reliability','coverage','occlusion','error'):
                    y = maps[key]
                    masks[key] = png(cv.applyColorMap(cv.normalize(y,None,0,255,cv.NORM_MINMAX,cv.CV_8U),cv.COLORMAP_VIRIDIS))
            records[f'V{k} · '+('Bulanık' if kind=='blur' else 'Normal')] = [frames,masks]
    dst.write_text(PAGE.replace('CREDITS',''.join(credits)).replace('DATASET',json.dumps(records,ensure_ascii=False)))


PAGE = """<!doctype html><html lang=tr><meta charset=utf-8><title>ClarityFrame V2</title>
<style>body{background:#10171b;color:#ecf4f5;font:16px system-ui;margin:3vw}
a,h2{color:#83ead1}select,button{padding:9px;background:#263840;color:white;border:0;margin:4px;border-radius:6px}
section{display:flex;gap:10px;overflow:auto}figure{margin:10px 0}img{display:block;image-rendering:pixelated;margin-top:8px}
p,li{color:#bacbd1;line-height:1.55}</style>
<h2>ClarityFrame / V2 · Yerel karşılaştırma</h2>
<select id=clip></select><button id=play>Oynat / durdur</button><select id=speed><option value=12>12 kare/sn</option><option value=3>3 kare/sn</option></select>
<button id=zoom>100% / 200%</button><input type=range min=0 max=11 value=6 id=pos><span id=num></span>
<section id=panels></section><p>Hedef, veri kümesindeki yüksek çözünürlüklü kırpımdır. Fark görünümü mevcut sürümle V2 arasındaki mutlak farkı 8 kat büyütür. Girdi 128 px, diğerleri 384 px. Oynatma hızı inceleme içindir.</p>
<h2>7. kare · Bölgesel ölçümler</h2><section id=maps></section>
<p>Her haritanın ölçeği bağımsızdır. Mor düşük, sarı yüksek değeri gösterir. Referans, seçilen karenin zaman farkıdır. Haritalar D aşamasından alınmıştır.</p>
<details><summary>Kaynaklar ve lisanslar</summary><p>Kırpma, ölçekleme, bulanıklık ve restorasyon uygulandı. <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0</a> · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p><ul>CREDITS</ul></details>
<script>
const data=DATASET, get=id=>document.getElementById(id), c=get('clip'),p=get('pos');
for(const key of Object.keys(data))c.add(new Option(key,key));
let scale=1,timer;
const cols=['Mevcut','V2','Hedef'].map(title=>{
 const fig=document.createElement('figure'),sel=document.createElement('select'),img=new Image();
 for(const name of Object.keys(data[c.value][0]))sel.add(new Option(name,name));
 sel.value=title;sel.onchange=show;fig.append(sel,img);get('panels').append(fig);return [sel,img]
});
function show(){get('num').textContent=(+p.value+1)+'/12';
 for(const [s,img] of cols){img.width=384*scale;img.src=data[c.value][0][s.value][p.value]}}
function change(){show();get('maps').replaceChildren();
 Object.values(data[c.value][1]).forEach((src,i)=>{let f=document.createElement('figure'),img=new Image();img.src=src;img.width=180;
 f.append(['Hareket','Referans','Güven','Kapsama','Örtülme','Hata'][i],img);get('maps').append(f)})}
c.onchange=change;p.oninput=show;get('zoom').onclick=()=>{scale=3-scale;show()};
function tick(){p.value=(+p.value+1)%12;show();timer=setTimeout(tick,1000/get('speed').value)}
get('play').onclick=()=>{if(timer){clearTimeout(timer);timer=null}else tick()};change()
</script></html>"""


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
