"""One additional real clip, evaluated after freezing the guard."""
import json
import numpy as np
import cv2 as cv
import torch
from hizli.maximum import maximum
from hizli.v2_real import moving, ROOT
from hizli.v2_object import load, restore
from hizli.v2_local_eval import previous, stabilize, metrics


def run():
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    model = load()
    low,high,score,loc = moving(19)
    base = np.stack([cv.resize(x,(384,384),interpolation=cv.INTER_AREA)
                     for x in maximum(iter(low),local_peak=True)])
    raw,v = previous(low,base,model[3],model[2])
    old = stabilize(raw) if v.any() else raw
    new,obj,ids = restore(low,base,model)
    np.savez(ROOT/'real19.npz',low=low,high=high,base=base,score=score,loc=loc)
    np.savez(ROOT/'19-real.npz',old=old,new=new,obj=obj,ids=ids)
    result = dict(old=metrics(old,high,low),new=metrics(new,high,low),score=score)
    (ROOT/'holdout.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(score,result['old']['ssim'],result['new']['ssim'])


if __name__=='__main__':
    run()
