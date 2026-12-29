"""Evaluate the finished EMA, with fixed masks and equal-texture control."""
import hashlib
import json
import cv2 as cv
import numpy as np
import torch
from hizli.v2_f8 import ROOT, MODEL, GUARD, KEYS, completed, modules, infer, samples
from hizli.v2_guard import matched, protect
from hizli.v2_eval import metrics


def compare(base,previous,raw,mask):
    out = protect(base,raw,mask)
    if not np.array_equal(out[mask==0],base[mask==0]):
        raise AssertionError('pixel drift outside mask')
    return dict(base=base,previous=previous,raw=raw,guard=out,control=matched(previous,out))


def regions(out,base):
    y,x = np.indices((128,128))
    d = np.stack([np.hypot(x-48-3*i,y-64) for i in range(12)]).repeat(3,1).repeat(3,2)
    for name,roi in [('inside',d<34),('outside',d>52)]:
        yield name,roi,float(np.any(out!=base,axis=-1)[roi].mean())


def run():
    if not completed():
        raise RuntimeError('Final Phase 8 weights unavailable')
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    net = modules()[1]()
    net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
    net.eval()
    rows = {}
    for key in KEYS:
        low,base,_,hr = samples(key)
        with np.load(GUARD/f'{key}.npz') as f:
            previous = f['out']
        with np.load(ROOT/f'{key}.features.npz') as f:
            inputs = {k:f[k] for k in f.files}
        mask = inputs.pop('mask')
        raw = infer(net,base,inputs)
        cases = compare(base,previous,raw,mask)
        row = {}
        for label,out in cases.items():
            stats = metrics(out,hr,low)
            stats['changed'] = float(np.any(out!=base,axis=-1).mean())
            if key.endswith('mixed'):
                for name,roi,changed in regions(out,base):
                    stats[name] = float(np.abs(out.astype('f')-hr)[roi].mean())
                    stats[name+'_changed'] = changed
            row[label] = stats
        rows[key] = row
        np.savez(ROOT/f'{key}.npz',raw=raw,guard=cases['guard'])
        print(key,*[round(row[m]['ssim'],5) for m in cases],flush=True)
        (ROOT/'metrics.json').write_text(json.dumps(dict(sha256=digest,rows=rows),indent=2,allow_nan=False))
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==digest


if __name__=='__main__':
    run()
