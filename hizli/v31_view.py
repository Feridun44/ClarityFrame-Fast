"""Create a local, frame-synchronized comparison from two verified renders."""
import base64
import csv
from pathlib import Path
import subprocess
import sys
from hizli.v31_audit import SOURCE, audit


def create(dst):
    dst.mkdir(parents=True,exist_ok=True)
    audit(dst)
    with (dst/'sahneler.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    movie = dst/'V3-V31.mp4'
    source = 'Amazing Vienna - Austria 2017 - 4K / Seezo Production / CC BY 3.0'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(SOURCE/'v3.mp4'),
        '-threads','2','-i',str(SOURCE/'v31.mp4'),'-filter_complex_threads','2','-filter_complex',
        '[0:v]scale=1280:576:flags=lanczos[a];[1:v]scale=1280:576:flags=lanczos[b];[a][b]hstack=inputs=2[v]',
        '-map','[v]','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','15',
        '-pix_fmt','yuv420p','-metadata','comment='+source+' / cropped, restored, scaled, side by side',
        '-movflags','+faststart','-n',str(movie)],check=True)
    options = ''.join(f'<option value="{r["Başlangıç sn"]}">{i+1} · {float(r["Başlangıç sn"]):.2f} sn · {float(r["SSIM farkı"]):+.5f}</option>'
                      for i,r in enumerate(rows))
    page = """<!doctype html><html lang=tr><meta charset=utf-8><title>Viyana · V3 / V3.1</title>
<style>body{background:#10171b;color:#eef4f4;font:16px system-ui;margin:3vw}a,h2{color:#83ead1}
button,select{font:inherit;margin:4px;border:none;padding:8px;border-radius:6px}video{width:100%}
header{display:flex;text-align:center}b{width:50%;padding:10px}p{line-height:1.6}</style>
<h2>Viyana · 60 saniye / 25 kare/sn</h2>
<header><b>V3</b><b>V3.1</b></header><video controls muted playsinline id=v src="data:video/mp4;base64,MOVIE"></video>
<p>Kesit · başlangıç · SSIM farkı <select onchange="v.currentTime=Number(this.value)">OPTIONS</select>
<button onclick="v.playbackRate=.25">¼ hız</button><button onclick="v.playbackRate=1">Normal hız</button>
<button onclick="v.pause();v.currentTime=Math.max(0,v.currentTime-.04)">−1 kare</button>
<button onclick="v.pause();v.currentTime+=.04">+1 kare</button></p>
<p>Artı değer V3.1’in hedefe daha yakın olduğunu gösterir. Ölçüm yan yana kodlamadan önce yapıldı.
Bu kaynak eğitimde kullanıldı. Klip, geçiş ve hareket kontrolü içindir.</p>
<a href="https://commons.wikimedia.org/wiki/File:Amazing_Vienna_-_Austria_2017_-_4K.webm">Amazing Vienna – Austria 2017 – 4K</a>
 · Seezo Production · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>
 · 36–96. saniyeler kırpıldı, ölçeklendi, restore edildi ve sessiz olarak yan yana yerleştirildi.</html>"""
    (dst/'izle.html').write_text(page.replace('OPTIONS',options).replace('MOVIE',base64.b64encode(movie.read_bytes()).decode()))


if __name__=='__main__':
    create(Path(sys.argv[1]))
