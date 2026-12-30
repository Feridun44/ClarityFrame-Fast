"""V5F: V5E followed by its AutoHD motion guide. Accept synchronized 1080p SDR renders only."""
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


def prepare(base, generated):
    # Base is the finished V5E stream, generated is the conservative motion guide.
    h,w = base.shape
    shrink = lambda x: cv.resize(x,(w//2,h//2),interpolation=cv.INTER_AREA)
    g = shrink(generated)
    if cv.absdiff(g,shrink(base)).mean()>24:
        raise ValueError('Unrelated motion guide')
    return cv.addWeighted(g,.6,shrink(base),.4,0),base.astype("f")-.45*generated,base


def stabilize(center, neighbours, grid, seam=0):
    guide,residual,base = center
    h,w = base.shape
    expand = lambda x: cv.resize(x,(w,h))
    acc = residual.copy()
    weight = np.ones_like(acc)
    motion = np.zeros_like(guide,dtype='f')
    for other,delta,_ in neighbours:
        if cv.absdiff(guide,other).mean()>18:
            continue
        flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f = flow.calc(guide,other,None)
        b = flow.calc(other,guide,None)
        p = grid+f
        warp = lambda x: cv.remap(x,p,None,cv.INTER_LINEAR)
        err = np.sum((f+warp(b))**2,axis=2)
        diff = cv.absdiff(guide,warp(other)).astype('f')
        valid = (err<1)&(diff<17)&(p[...,0]>1)&(p[...,1]>1)&(p[...,0]<guide.shape[1]-2)&(p[...,1]<guide.shape[0]-2)
        conf = valid/(1+err*2+(diff/10)**2)
        motion = np.maximum(motion,conf*np.clip((np.linalg.norm(f,axis=2)-.6)/3,0,1))
        aligned = cv.remap(delta,expand(p)*2+.5,None,cv.INTER_CUBIC)
        mismatch = cv.blur((aligned-residual)**2,(9,9))
        alpha = expand(conf.astype('f'))*(.62+.4*seam)/(1+mismatch/(320+600*seam))
        acc += alpha*aligned
        weight += alpha
    # Reintroduce only bounded coherent high frequencies.
    stable = acc/weight
    fine = stable-cv.GaussianBlur(stable,(0,0),1.7)
    gain = (.06+.18*expand(motion))*np.minimum(1,(weight-1)*2)
    out = base+(stable-residual)+np.clip(gain*fine,-4,4)
    return np.clip(out+.5,16,235).astype('uint8')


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
               '-c:a','copy','-c:v','libx264','-threads','3','-preset','veryfast','-crf','11',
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
