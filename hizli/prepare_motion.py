"""Generate silent, aligned RGB training sequences from licensed 1080p shots."""
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
from hizli.akis import akis_bul
from hizli.degrade import _h264

CENTERS = {124511555:(50,49),49683884:(77,35),57510685:(87,35),58554844:(76,39),
           58555128:(92,32),58555625:(73,30),58795466:(83,30),58795467:(61,41),58797224:(74,38)}
VALID = {58554844, 58795467}


def save_clip(path, hr, rng):
    blurred = rng.uniform(.25,1.5)
    lr = np.array([cv2.resize(cv2.GaussianBlur(f,(7,7), blurred), (96,96),
                              interpolation=cv2.INTER_AREA) for f in hr])
    if rng.random() < .55:
        lr = np.array([cv2.addWeighted(f,1.5,cv2.GaussianBlur(f,(5,5),1),-.5,0) for f in lr])
    lr = _h264(lr, '-preset', 'veryfast', '-crf', rng.integers(18,34))
    flow = np.stack([akis_bul(f, prev) for f,prev in zip(lr, [None,*lr])])
    path.mkdir(parents=True,exist_ok=True)
    for f, a in [('lr',lr),('hr',hr),('akis',flow.astype('float16'))]:
        np.save(path/f, a)


def prepare(folder, out):
    rng = np.random.default_rng(101)
    for key, (cx,cy) in CENTERS.items():
        if not (folder / f"{key}.webm").exists():
            continue
        group = 'val' if key in VALID else 'train'
        for j, sec in enumerate((4,9,15,23,32,43,56,68)):
            x = int(np.clip(cx*12.8-360,0,1200))
            y = int(np.clip(cy*12-360,0,360))
            raw = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-ss',str(sec),
                  '-i',str(folder/f'{key}.webm'),'-an','-vf',f'crop=720:720:{x}:{y}',
                  '-frames:v','20','-pix_fmt','rgb24','-f','rawvideo','-'])
            shot = np.frombuffer(raw,np.uint8).reshape(-1,720,720,3)
            if len(shot) < 20:
                continue
            for i,dy in enumerate((-155,0,136)):
                size = int(rng.integers(300,540))
                u = int(np.clip(cx*12.8-x-size/2+rng.integers(-110,110),0,720-size))
                v = int(np.clip(cy*12-y-size/2+dy,0,720-size))
                hr = np.stack([cv2.resize(f[v:v+size,u:u+size],(288,288),interpolation=cv2.INTER_AREA) for f in shot])
                if cv2.absdiff(hr[0],hr[-1]).mean() > 1:
                    save_clip(out/group/'face'/f'{key}_{3*j+i:03}',hr,rng)
        print(key,group,flush=True)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]))
