"""Two independent camera sources. Moving ellipse, never use its coordinates in inference."""
import json
import numpy as np
import cv2 as cv
import torch
from hizli.v2_exposure import shutter
from hizli.v2_guard import load, confidence, guarded_mask
from hizli.v2_guard_data import ROOT, moving
from hizli.v2_object import load as load_previous, classify, choose


def run():
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    net = load()
    direction = load_previous()[0]
    results = {}
    for k,v in [(17,(-2,4)),(18,(4,-3))]:
        source = moving(k)[0]
        y,x = np.indices((128,128))
        dist = np.stack([np.hypot((x-65)/45,(y-34-5*i)/25) for i in range(12)])
        w = np.clip((1-dist)*10,0,1)[...,None]
        smeared = np.stack([cv.filter2D(a,-1,shutter(*v)) for a in source])
        low = np.rint(source+(smeared.astype('f')-source)*w).astype('uint8')
        # Evaluate detector support only. No claim of restored output quality.
        ids = choose(classify(low,direction))
        mask = guarded_mask(low,low,low,confidence(low,net),ids)
        results[k] = dict(inside=float((mask[dist<.75]>0).mean()),
                          outside=float((mask[dist>1.2]>0).mean()))
    print(results)
    (ROOT/'holdout.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    run()
