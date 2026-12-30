"""Claude's half-strength blend and evidence-limited transfer over protected V2."""
import hashlib
import json
import cv2 as cv
import numpy as np
import torch
from hizli.v2 import gray, band, blur
from hizli.v2_f8 import ROOT, MODEL, GUARD, KEYS, completed, modules, samples
from hizli.v2_f8_eval import regions
from hizli.v2_guard import protect
from hizli.v2_eval import metrics


def transfer(previous,delta,mask):
    """Keep only high frequencies supported by the frozen V2 luminance."""
    output = []
    for b,d in zip(previous,delta,strict=True):
        texture = band(gray(b))
        proposal = band(d)
        evidence = blur(texture*proposal,2)
        norm = np.sqrt(blur(texture**2,2)*blur(proposal**2,2)+1)
        weight = np.clip(evidence/norm,0,1)
        extra = np.clip(proposal*.5,-5,5)*weight
        output.append(np.clip(np.rint(b+extra[...,None]),0,255).astype('uint8'))
    return protect(previous,np.stack(output),mask)


@torch.inference_mode()
def variants(net,base,inputs,previous,mask):
    ops,_ = modules()
    half,delta,full = [],[],[]
    for i,b in enumerate(base):
        args = ops.tz(*[[inputs[k][i]] for k in ('x','z','A','G')])
        y = torch.from_numpy(gray(b))[None,None]/255
        taban,result = net(*args,y)
        if not torch.isfinite(taban+result).all():
            raise ValueError('non-finite luminance')
        for pred,frames in (((taban+result)*.5,half),(result,full)):
            d = ((pred-y)*255)[0,0].numpy()
            frames.append(np.clip(np.rint(b+d[...,None]),0,255).astype('uint8'))
        delta.append(((result-taban)*255)[0,0].numpy())
    return np.stack(full),protect(base,np.stack(half),mask),transfer(previous,delta,mask)


def run():
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    ref = json.loads((ROOT/'metrics.json').read_text())
    if not completed() or hashlib.sha256(MODEL.read_bytes()).hexdigest()!=ref['sha256']:
        raise RuntimeError('Different checkpoint')
    net = modules()[1]()
    net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
    net.eval()
    rows = {}
    for key in KEYS:
        low,base,_,hr = samples(key)
        previous = np.load(GUARD/f'{key}.npz')['out']
        with np.load(ROOT/f'{key}.features.npz') as f:
            inputs = {k:f[k] for k in f.files}
        mask = inputs.pop('mask')
        raw,half,extra = variants(net,base,inputs,previous,mask)
        ref_raw = np.load(ROOT/f'{key}.npz')['raw']
        if np.max(cv.absdiff(raw.reshape(-1,384,3),ref_raw.reshape(-1,384,3)))>1:
            raise ValueError('unmatched full output')
        row = {}
        for name,out in [('half',half),('extra',extra)]:
            assert np.array_equal(out[mask==0],base[mask==0])
            stats = metrics(out,hr,low)
            stats['changed'] = float(np.any(out!=base,axis=-1).mean())
            stats['vs_v2'] = float(np.any(out!=previous,axis=-1).mean())
            if key.endswith('mixed'):
                for label,roi,changed in regions(out,base):
                    stats[label] = float(np.abs(out.astype('f')-hr)[roi].mean())
                    stats[label+'_changed'] = changed
            row[name] = stats
        rows[key] = row
        np.savez(ROOT/f'{key}.blend.npz',half=half,extra=extra)
        print(key,row['half']['ssim'],row['extra']['ssim'],flush=True)
        (ROOT/'blend.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
