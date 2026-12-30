"""Controlled moving occluder-shaped blur region, evaluated separately from camera footage."""
import json
import torch
import cv2 as cv
import numpy as np
from hizli.v2_object import load, restore
from hizli.v2_local_eval import previous, shutter, stabilize
from hizli.v2_real import ROOT, TEST
from hizli.maximum import maximum


def run():
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    model = load()
    rows = {}
    y,x = np.indices((128,128))
    for k,v in zip(TEST,[(1,-4),(5,1),(2,3),(-3,1),(0,4),(4,0)],strict=True):
        with np.load(ROOT/f'real{k}.npz') as a:
            source,hr = a['low'],a['high']
        dist = np.stack([np.hypot(x-48-3*i,y-64) for i in range(len(source))])
        alpha = np.clip((44-dist)/4,0,1)[...,None]
        blurred = np.stack([cv.filter2D(a,-1,shutter(*v)) for a in source])
        low = np.rint(source+(blurred.astype('f')-source)*alpha).astype('uint8')
        base = np.stack([cv.resize(a,(384,384),interpolation=cv.INTER_AREA)
                         for a in maximum(iter(low),local_peak=True)])
        raw,vec = previous(low,base,model[3],model[2])
        old = stabilize(raw) if vec.any() else raw
        new,obj,ids = restore(low,base,model)
        np.savez(ROOT/f'{k}-mixed.npz',old=old,new=new,obj=obj,ids=ids,low=low,high=hr)
        row = {'vector':v}
        for label,mask in [('inside',dist<34),('outside',dist>52)]:
            region = mask.repeat(3,1).repeat(3,2)
            row[label] = [float(np.abs(a.astype('f')-hr)[region].mean()) for a in (old,new)]
        rows[k] = row
        print(k,row,flush=True)
        (ROOT/'regions.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    run()
