"""Same frozen A and L as the first round. No test inputs in fitting."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.v2_exposure import ROOT, TEST, fit, bank, restore, stabilize
from hizli.v2 import gray, temporal
from hizli.v2_eval import metrics

OLD = Path('veri/v2bolge')


def run():
    cv.setNumThreads(1)
    model = bank()
    weights = fit()
    np.savez_compressed(ROOT/'shutter.npz',baseline=model[0],vectors=model[1],
                        signatures=model[2],weights=weights)
    print('weights',weights,flush=True)
    rows = {}
    for k in TEST:
        for kind in ('clean','blur'):
            key = f'{k}-{kind}'
            data = np.load(OLD/f'{key}.npz')
            x,b,hr = (data[name] for name in ('low','base','high'))
            out,v = restore(x,b,model,weights)
            seq = [out[0]]
            for i in range(1,len(x)):
                y,p = gray(x[i]),gray(x[i-1])
                seq.append(temporal(out[i],seq[-1],y,p)
                           if v.any() and np.abs(y-p).mean()<36 else out[i])
            seq = np.stack(seq)
            both = stabilize(out) if v.any() else out
            np.savez(ROOT/f'{key}.npz',raw=out,stable=seq,both=both)
            old = json.loads((OLD/f'{key}.json').read_text())
            row = {m:old[m] for m in 'AL'}
            row.update(P=metrics(out,hr,x),S=metrics(seq,hr,x),B=metrics(both,hr,x),motion=v.tolist())
            rows[key] = row
            print(key,v,*[round(row[m]['ssim'],5) for m in 'ALPSB'],flush=True)
    (ROOT/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
