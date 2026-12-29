"""Audit newly inferred masks independently from the frozen-mask experiment."""
import json
import time
import cv2 as cv
import numpy as np
import torch
from hizli.v2_f8 import ROOT, KEYS, samples, load, confidence, guarded_mask, protect
from hizli.v2_object import load as load_previous, restore as previous
from hizli.v2_guard_eval import score


def run():
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    model, detector = load_previous(),load()
    rows = {}
    for key in KEYS:
        low,base,_,hr = samples(key)
        old,_,ids = previous(low,base,model)
        mask = guarded_mask(low,base,old,confidence(low,detector),ids)
        np.save(ROOT/f'{key}.live.npy',mask)
        path = ROOT/f'{key}.npz'
        while not path.exists():
            time.sleep(2)
        with np.load(path) as f:
            frozen,raw = f['guard'],f['raw']
        live = protect(base,raw,mask)
        assert np.array_equal(live[mask==0],base[mask==0])
        rows[key] = dict(changed=float(np.any(live!=frozen,axis=-1).mean()),
                         ssim=score(live,hr),frozen=score(frozen,hr))
        print(key,rows[key],flush=True)
        (ROOT/'replay.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    run()
