"""Assemble the four fixed review windows after production. No input to restoration."""
import argparse
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np
from .perceptual_review import frames

SHOTS = [('tas',44,330,818),('tren',164,202,1050),('inek',243,330,900),('sarmasik',379,300,502)]


def encode(path, size, fps):
    cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',size,
         '-r',str(fps),'-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
         '-c:v','libx264','-threads','3','-preset','veryfast','-crf','12','-movflags','+faststart',str(path)]
    return sp.Popen(cmd,stdin=sp.PIPE)


def reel(raw, out, old, other):
    header=np.full((64,1440,3),(38,27,17),'uint8')
    for j,t in enumerate(('Onceki','V4-B','V4-B + CPU','Diger arac')):
        cv.putText(header,t,(j*360+16,42),cv.FONT_HERSHEY_SIMPLEX,.89,(235,235,235),2,cv.LINE_AA)
    stats={}
    with encode(out/'Karsilastirma.mp4','1440x1184',30) as compare, encode(out/'V4-Deneme.mp4','1080x1920',30) as demo:
        for name,start,x,y in SHOTS:
            stats[name]=json.loads((out/name/'key.json').read_text())
            streams=[frames(old,start,33),frames(raw/(name+'_v4b.mp4'),0,33),
                     frames(out/(name+'.mp4'),0,33),frames(other,start,33)]
            window=[]
            for i,images in enumerate(zip(*streams,strict=True)):
                demo.stdin.write(images[2].tobytes())
                columns=[np.vstack([cv.resize(a,(360,640),interpolation=cv.INTER_AREA),a[y:y+480,x:x+360]]) for a in images]
                screen=np.vstack([header,np.hstack(columns)])
                if i==16:
                    cv.imwrite(str(out/(name+'.png')),screen)
                compare.stdin.write(screen.tobytes())
                window.append(screen)
            for screen in window:
                cv.putText(screen,'0.25x',(1352,39),cv.FONT_HERSHEY_SIMPLEX,.7,(210,240,155),2,cv.LINE_AA)
                packet=screen.tobytes()
                for _ in range(4):
                    compare.stdin.write(packet)
            del window
        for p in (compare,demo):
            p.stdin.close()
            if p.wait():
                raise RuntimeError('Encoding failed')
    (out/'scores.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    cv.setNumThreads(1)
    p=argparse.ArgumentParser()
    for key in ('raw','out','old','other'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    reel(a.raw,a.out,a.old,a.other)
