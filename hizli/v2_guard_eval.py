"""No target data reaches the mask. Report equal-texture control and actual drift."""
import json
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from hizli.metrics import ssim_y
from hizli.v2_guard import confidence, load, guarded_mask, protect, matched
from hizli.v2_guard_data import OLD, ROOT, TEST


def samples(key):
    k,kind = key.split('-')
    with np.load(OLD/f'{key}.npz') as saved:
        before = saved['new']
        if kind=='mixed':
            return saved['low'],np.load(ROOT/f'base{k}.npy'),before,saved['high']
    src = OLD/f'real{k}.npz' if kind=='real' else Path('veri/v2bolge')/f'{key}.npz'
    with np.load(src) as data:
        return data['low'],data['base'],before,data['high']


def score(out,hr):
    return float(np.mean([ssim_y(a[...,::-1],b[...,::-1]) for a,b in zip(out,hr,strict=True)]))


def run():
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    model = load()
    rows = {}
    y,x = np.indices((128,128))
    dist = np.stack([np.hypot(x-48-3*i,y-64) for i in range(12)]).repeat(3,1).repeat(3,2)
    for kind in ('mixed','clean','real','blur'):
        for k in TEST+((19,) if kind=='real' else ()):
            key = f'{k}-{kind}'
            low,base,before,hr = samples(key)
            p = confidence(low,model)
            ids = np.load(OLD/f"{key}.npz")["ids"]
            mask = guarded_mask(low,base,before,p,ids)
            out = protect(base,before,mask)
            assert np.array_equal(out[mask==0],base[mask==0])
            control = matched(before,out)
            row = {name:score(a,hr) for name,a in
                   [('base',base),('previous',before),('control',control),('protected',out)]}
            row['area'] = float((mask>0).mean())
            if kind=='mixed':
                for name,region in [('inside',dist<34),('outside',dist>52)]:
                    row[name] = [float(np.abs(a.astype('f')-hr)[region].mean()) for a in (base,before,out)]
                    row[name+'_change'] = [float(np.any(a!=base,axis=-1)[region].mean()) for a in (before,out)]
            rows[key] = row
            np.savez(ROOT/f'{key}.npz',mask=mask.astype('f2'),out=out,prob=p)
            print(key,*[round(row[n],5) for n in ('base','previous','control','protected','area')],flush=True)
    (ROOT/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
