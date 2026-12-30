"""V5G: V5F followed by its AutoHD motion guide. Accept synchronized 1080p SDR renders only."""
import argparse
import json
import os
import subprocess as sp
import tempfile
from contextlib import contextmanager, ExitStack
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np


def inspect(path):
    data = json.loads(sp.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,r_frame_rate,avg_frame_rate,color_space,pix_fmt:frame=best_effort_timestamp_time',
        '-of','json',str(path)]))
    s = data['streams'][0]
    rate = Fraction(s['r_frame_rate'])
    times = [float(f['best_effort_timestamp_time']) for f in data['frames']]
    if (sorted([s['width'],s['height']]) != [1080,1920] or s.get('color_space') != 'bt709'
            or s['pix_fmt'] != 'yuv420p' or rate != Fraction(s['avg_frame_rate']) or not times
            or any(abs(t-i/float(rate)) > .001 for i,t in enumerate(times))):
        raise ValueError('Expected aligned CFR BT.709 yuv420p at 1080p, starting at zero')
    return s['width'],s['height'],rate,len(times)


@contextmanager
def reader(path):
    with sp.Popen(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(path),
                   '-map','0:v:0','-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE) as p:
        try:
            yield p.stdout
            if p.stdout.read(1) or p.wait():
                raise ValueError('Unexpected frame count or decode error')
        finally:
            if p.poll() is None:
                p.terminate()


def plane(pipe, w, h):
    n = w*h
    buf = pipe.read(n*3//2)
    if len(buf) != n*3//2:
        raise ValueError('Truncated video')
    return np.frombuffer(buf,np.uint8,count=n).reshape(h,w),buf[n:]


from .perceptual_review import common_motion


def prepare(base, generated):
    small = lambda x: cv.resize(x,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
    guide = small(generated)
    view = small(base).astype('f')
    if np.mean(np.abs(view-guide))>24:
        raise ValueError('Unrelated motion guide')
    band = view-cv.GaussianBlur(view,(0,0),2.5)
    return guide,band,base


def stabilize(center, neighbours, grid, seam=0):
    guide,band,base = center
    total = band.copy()
    weight = np.ones_like(band)
    for other,detail,_ in neighbours:
        if cv.absdiff(guide,other).mean()>18:
            continue
        pos,valid = common_motion(guide,other)
        error = cv.absdiff(guide,cv.remap(other,pos,None,cv.INTER_LINEAR)).astype('f')
        aligned = cv.remap(detail,pos,None,cv.INTER_CUBIC)
        disagreement = cv.blur((aligned-band)**2,(5,5))
        alpha = valid.astype('f')*(.8+.35*seam)/(1+(error/12)**2+disagreement/320)
        alpha[error>23]=0
        total += alpha*aligned
        weight += alpha
    # Limit local energy loss while leaving unsupported details alone.
    clean = total/weight
    rms = lambda x: cv.blur(x*x,(17,17))
    gain = np.clip(np.sqrt((rms(band)+4)/(rms(clean)+4)),1,1.24)
    delta = clean-band+clean*(gain-1)*np.minimum(1,(weight-1)*2)
    # Rebalance the upper band only where motion has support.
    support = np.minimum(1,(weight-1)*2)
    restored = clean*gain
    fine = restored-cv.GaussianBlur(restored,(0,0),1.15)
    delta += support*np.clip(fine*.105,-3,3)
    h,w = base.shape
    correction = cv.resize(np.clip(delta,-12,12),(w,h),interpolation=cv.INTER_CUBIC)
    return np.clip(base+correction+.5,16,235).astype('uint8')


def render(base, generated, output, cuts=(), replacements=(), joins=()):
    cv.setNumThreads(3)
    w,h,rate,n = meta = inspect(base)
    if inspect(generated) != meta:
        raise ValueError('Video timing or dimensions differ')
    bounds = [0,*cuts,n]
    if bounds != sorted(set(bounds)):
        raise ValueError('Invalid scene boundaries')
    shots = {}
    for start,path in replacements:
        if start not in bounds[:-1] or start in shots:
            raise ValueError('Expected a unique shot start')
        if inspect(path) != (w,h,rate,bounds[bounds.index(start)+1]-start):
            raise ValueError('Replacement must cover exactly one shot')
        shots[start] = path
    grid = np.indices((h//2,w//2),dtype='f')[::-1].transpose(1,2,0)
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as folder:
        target = Path(folder)/'out.mp4'
        cmd = ['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','yuv420p',
               '-s',f'{w}x{h}','-r',str(rate),'-i','-','-i',str(base),'-map','0:v','-map','1:a?',
               '-c:a','copy','-c:v','libx264','-threads','3','-preset','veryfast','-crf','8',
               '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
               '-movflags','+faststart',str(target)]
        with reader(base) as a, reader(generated) as b, sp.Popen(cmd,stdin=sp.PIPE) as enc:
            def emit(item, others, frame):
                seam = max([0]+[min(1,(5-abs(frame-j+.5))/3) for j in joins])
                enc.stdin.write(stabilize(item[0],[v[0] for v in others if v],grid,seam).tobytes())
                enc.stdin.write(item[1])
            for start,end in zip(bounds,bounds[1:]):
                with ExitStack() as stack:
                    alt = stack.enter_context(reader(shots[start])) if start in shots else None
                    prev = cur = None
                    for i in range(start,end):
                        y,uv = plane(a,w,h)
                        g,_ = plane(b,w,h)
                        if alt:
                            g,_ = plane(alt,w,h)
                        nxt = prepare(y,g),uv
                        if cur:
                            emit(cur,[prev,nxt],i-1)
                        prev,cur = cur,nxt
                        if i%30 == 0:
                            print(i,n,flush=True)
                    emit(cur,[prev],end-1)
            enc.stdin.close()
            if enc.wait():
                raise ValueError('Encoding failed')
        if inspect(target) != meta:
            raise ValueError('Output verification failed')
        os.link(target,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','generated','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--cuts',type=int,nargs='*',default=[])
    parser.add_argument('--shot',nargs=2,action='append',default=[])
    parser.add_argument("--joins",type=int,nargs="*",default=[])
    args = parser.parse_args()
    render(args.base,args.generated,args.output,args.cuts,[(int(k),p) for k,p in args.shot],args.joins)
