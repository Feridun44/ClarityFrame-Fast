"""Offline shot selection. No reference frame or source label enters choose()."""
import json
import numpy as np
import cv2 as cv
from hizli.v2_f8 import KEYS,ROOT,GUARD,samples
from hizli.v2 import gray
from hizli.v2_eval import metrics


def choose(low,mask,previous,half):
    # A broad exposure needs the dedicated deblurring path. For sparse
    # corrections require both better reprojection and stable correction energy.
    area = (mask>0).mean()
    if area>.25 or not mask.any() or (area>.05 and (mask>.9).mean()>.5*area):
        return previous
    def errors(seq):
        residual = np.stack([gray(cv.resize(b,a.shape[1::-1],interpolation=cv.INTER_AREA))-gray(a)
                             for a,b in zip(low,seq,strict=True)])
        return np.abs(residual).mean(),np.abs(np.diff(residual,axis=0)).mean()
    a,b = errors(previous),errors(half)
    return half if b[0]<a[0] and b[1]<=a[1] else previous


def run():
    cv.setNumThreads(1)
    result = {}
    for key in KEYS:
        low,base,_,hr = samples(key)
        previous = np.load(GUARD/f'{key}.npz')['out']
        mask = np.load(ROOT/f'{key}.features.npz')['mask']
        half = np.load(ROOT/f'{key}.blend.npz')['half']
        selected = choose(low,mask,previous,half)
        assert np.array_equal(selected[mask==0],base[mask==0])
        result[key] = dict(mode='half' if selected is half else 'previous',**metrics(selected,hr,low))
    (ROOT/'selection.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for group in ('real','clean','mixed','blur'):
        rows = [r for k,r in result.items() if k.endswith(group)]
        print(group,[k for k,v in result.items() if k.endswith(group) and v['mode']=='half'],
              *[np.mean([r[n] for r in rows if r[n] is not None]) for n in ('ssim','jitter')])


if __name__=='__main__':
    run()
