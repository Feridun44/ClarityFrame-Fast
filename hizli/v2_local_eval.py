"""Frozen previous candidate vs spatially varying shutter on identical frames."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from hizli.v2_bench import TEST
from hizli.v2_eval import metrics
from hizli.v2_exposure import restore as previous, stabilize, shutter
from hizli.v2_real import ROOT
from hizli.v2_object import load, restore, classify, choose, VECTORS
from hizli.v2_bench import clip


def directions(net):
    rows = []
    for k in (17,18):
        low = clip(k,12,'egitim')[0]
        for v in ((1,-4),(5,1),(2,3),(-3,1),(0,4),(4,0)):
            blurred = np.stack([cv.filter2D(a,-1,shutter(*v)) for a in low])
            mixed = low.copy()
            mixed[:,:,64:] = blurred[:,:,64:]
            ids = choose(classify(mixed,net))
            vectors = VECTORS[ids[:,:,4:]]
            err = np.minimum(np.linalg.norm(vectors-v,axis=-1),np.linalg.norm(vectors+v,axis=-1))
            rows.append([k,*v,float((err<1).mean()),float((ids[:,:,:3]!=0).mean())])
    return rows


def run():
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    model = load()
    (ROOT/'direction.json').write_text(json.dumps(directions(model[0])))
    rows = {}
    for kind in ('real','blur','clean'):
        for k in TEST:
            key = f'{k}-{kind}'
            real = kind=='real'
            path = ROOT/f'real{k}.npz' if real else Path(f'veri/v2bolge/{key}.npz')
            with np.load(path) as data:
                low,base,hr = data['low'],data['base'],data['high']
            if real:
                raw,v = previous(low,base,model[3],model[2])
                old = stabilize(raw) if v.any() else raw
            else:
                old = np.load(f'veri/v2poz/{key}.npz')['both']
            new,obj,ids = restore(low,base,model)
            np.savez(ROOT/f'{key}.npz',old=old,new=new,obj=obj,ids=ids)
            row = dict(old=metrics(old,hr,low),new=metrics(new,hr,low),
                       active=float((ids>0).mean()),moving=float(obj.mean()))
            print(key,*[round(row[m]['ssim'],5) for m in ('old','new')],round(row['active'],3),flush=True)
            rows[key] = row
            (ROOT/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
