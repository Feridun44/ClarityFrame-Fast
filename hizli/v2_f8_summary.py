"""Report clip-weighted means. Undefined temporal scores are excluded."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from hizli.v2_f8 import ROOT, KEYS

LABELS = dict(base='Maksimum Kalite',previous='Korumalı V2',raw='Faz 8',guard='Maskeli Faz 8',control='Eş dokulu V2',half='Maskeli yarım güç',extra='V2 + sınırlı doku')
GROUPS = dict(real='Gerçek hareket',mixed='Hareketli bölgeye ek pozlama',clean='Normal',blur='Tüm kareye ek pozlama')


def summarize(dst):
    data = json.loads((ROOT/'metrics.json').read_text())
    rows = data['rows']
    for key,variants in json.loads((ROOT/'blend.json').read_text()).items():
        rows[key].update(variants)
    assert set(rows)==set(KEYS)
    with (dst/'kesitler.csv').open('w',encoding='utf-8-sig') as f:
        keys = list(rows['5-mixed']['extra'])
        writer = csv.DictWriter(f,fieldnames=['clip','mode',*keys])
        writer.writeheader()
        for key,cases in rows.items():
            for name,stats in cases.items():
                writer.writerow(dict(clip=key,mode=LABELS[name],**stats))
    table = []
    for group,title in GROUPS.items():
        subset = [v for k,v in rows.items() if k.endswith(group)]
        table += [f'## {title}', '', '| Yöntem | SSIM ↑ | PSNR ↑ | Doku korelasyonu ↑ | Titreme ↓ | Temelden farklı piksel |',
                  '|---|---:|---:|---:|---:|---:|']
        for name,label in LABELS.items():
            def avg(metric):
                return np.mean([r[name][metric] for r in subset if r[name][metric] is not None])
            table.append(f"| {label} | {avg('ssim'):.5f} | {avg('psnr'):.2f} | {avg('corr'):.4f} | {avg('jitter'):.4f} | %{avg('changed')*100:.2f} |")
            if group=='mixed':
                print(label,*[round(avg(k),5) for k in ('inside','outside','outside_changed')])
        wins = sum(r['guard']['ssim']>r['previous']['ssim'] for r in subset)
        valid = sum(r['guard']['jitter'] is not None for r in subset)
        table += ['',f'Maskeli Faz 8, korumalı V2’yi SSIM ölçümünde {wins}/6 kesitte geçti. Titreme ölçümü {valid} kesitte geçerli.', '']
    (dst/'sonuclar.md').write_text('\n'.join(table)+'\n\nAğırlık dosyası SHA-256 kaydı '+data['sha256']+'\n')


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
