"""Compare the baseline without transfer and trained peak transfer on the same inputs."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from hizli.evaluate_direct import measure
from hizli.maximum import maximum
from hizli.temporal_metrics import gecerli_ciftler
from hizli.train_anim2 import exposure


def check(path, simulate, dest, local=False, mode=True):
    n = 10 if simulate else 20
    low, hr = [np.load(path/(k+'.npy'),mmap_mode='r')[:n] for k in ('lr','hr')]
    if simulate:
        low = [exposure(a,6,3,.65) for a in low]
    valid = gecerli_ciftler(low)
    results = {}
    for key in ('old','new'):
        seq = (cv.cvtColor(a,cv.COLOR_RGB2BGR) for a in low)
        results[key] = [cv.cvtColor(cv.resize(a,hr.shape[2:0:-1],interpolation=cv.INTER_AREA),
                                    cv.COLOR_BGR2RGB) for a in maximum(seq,peak=mode if key=='new' else False,local_peak=local and key=='new')]
    scores = [measure(seq,hr,valid) for seq in results.values()]
    print('RESULT',path.name,json.dumps(scores),flush=True)
    if dest:
        np.savez(dest/(path.name+'.npz'),hr=hr,**results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate',action='store_true')
    parser.add_argument('--dest',type=Path)
    parser.add_argument('roots',nargs='+',type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--local',action='store_true')
    modes.add_argument('--mode',choices=['fixed','motion'])
    args = parser.parse_args()
    cv.setNumThreads(2)
    seen = set()
    for root in args.roots:
        for path in sorted((root/'dogrulama').glob('v*_000')):
            if path.name not in seen:
                seen.add(path.name)
                check(path,args.simulate,args.dest,args.local,args.mode or True)
