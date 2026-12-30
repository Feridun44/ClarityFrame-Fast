"""Real motion pairs. The input is downsampled directly from camera footage."""
import subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.v2_bench import TEST
from hizli.v2_exposure import TRAIN
from hizli.maximum import maximum

ROOT = Path('veri/v2yerel')


def moving(k):
    path = Path('veri/ham' if k<21 else 'veri/ham4k')/f'v{k:02}.webm'
    raw = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-ss','3','-threads','3',
        '-i',str(path),'-frames:v','24','-vf','scale=960:540:flags=area',
        '-pix_fmt','bgr24','-f','rawvideo','-'])
    hr = np.frombuffer(raw,'uint8').reshape(-1,540,960,3)
    if len(hr)<12:
        raise ValueError(path)
    low = np.stack([cv.resize(a,(320,180),interpolation=cv.INTER_AREA) for a in hr])
    dis = cv.DISOpticalFlow_create(1)
    y = [cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in low]
    energy = []
    for a,b in zip(y,y[1:]):
        f = dis.calc(a,b,None)
        energy.append(np.minimum(np.linalg.norm(f,axis=2),10) if cv.absdiff(a,b).mean()<40 else np.zeros_like(a))
    score,t,r,c = max((np.mean([e[r:r+128,c:c+128].mean() for e in energy[t:t+11]]),t,r,c)
                      for t in range(0,len(hr)-11,3) for r in (0,26,52) for c in range(0,193,32))
    return (low[t:t+12,r:r+128,c:c+128].copy(),
            hr[t:t+12,r*3:r*3+384,c*3:c*3+384].copy(),float(score),(t,r,c))


def cache():
    ROOT.mkdir(exist_ok=True,parents=True)
    assert not set(TRAIN)&set(TEST)
    for k in TRAIN+TEST:
        path = ROOT/f'real{k}.npz'
        if path.exists():
            continue
        low,high,score,loc = moving(k)
        base = np.stack([cv.resize(x,(384,384),interpolation=cv.INTER_AREA)
                         for x in maximum(iter(low),local_peak=True)])
        print(k,score,loc,flush=True)
        np.savez(path,low=low,high=high,base=base,score=score,loc=loc)


if __name__=='__main__':
    cv.setNumThreads(1)
    cache()
