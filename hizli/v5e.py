"""Offline SeedVR2 finishing. Accept synchronized 1080p SDR renders only."""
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
    h,w = base.shape
    small = lambda y: cv.resize(y,(w//3,h//3),interpolation=cv.INTER_AREA)
    blur = lambda y: cv.GaussianBlur(y,(0,0),2.1)
    y = generated.astype('f')
    low = blur(y)
    guide = small(base)
    diff = cv.GaussianBlur(small(generated).astype('f')-guide,(0,0),2)
    if np.abs(diff).mean() > 18:
        raise ValueError('Unrelated generated frame or wrong timing')
    # Pull broad tones toward the conservative reconstruction. Avoid edge doubling.
    trust = cv.resize(1/(1+(diff/14)**2),(w,h))
    body = low - cv.resize(diff,(w,h))*.78
    return guide,small(generated),body,y-low,trust,base


def stabilize(center, neighbours, grid, seam=0):
    guide,view,body,detail,trust,base = center
    h,w = detail.shape
    # Stabilize the disagreement with the base, never the moving subject itself.
    offset = cv.resize(body-base,(w//3,h//3),interpolation=cv.INTER_AREA)
    acc = offset.copy()
    den = np.ones_like(offset)
    # V5E: symmetric three-frame window. Keep center weight above either neighbour.
    energy = detail**2
    total = detail.copy()
    weight = np.ones_like(detail)
    for other in neighbours:
        if cv.absdiff(guide,other[0]).mean() > 18:
            continue
        flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        # Refine motion on the generated texture, checking against independent base pixels.
        mix = .65*(1-seam)
        a = cv.addWeighted(guide,1-mix,view,mix,0)
        z = cv.addWeighted(other[0],1-mix,other[1],mix,0)
        f = flow.calc(a,z,None)
        b = flow.calc(z,a,None)
        p = grid+f
        back = cv.remap(b,p,None,cv.INTER_LINEAR)
        error = np.sum((f+back)**2,axis=2)
        valid = (p[...,0]>=1)&(p[...,1]>=1)&(p[...,0]<view.shape[1]-2)&(p[...,1]<view.shape[0]-2)
        phot = cv.absdiff(guide,cv.remap(other[0],p,None,cv.INTER_LINEAR))
        conf = valid/(1+error*3+(phot.astype('f')/9)**2)
        conf[(error > 1.0) | (phot > 18)] = 0
        delta = cv.resize(other[2]-other[5],(w//3,h//3),interpolation=cv.INTER_AREA)
        conf *= 1+seam*.7
        acc += cv.remap(delta,p,None,cv.INTER_LINEAR)*conf
        den += conf
        # Convert centre coordinates between grids, preserving fractional displacement.
        pos = cv.resize(p,(w,h))*3+1
        warped = cv.remap(other[3],pos,None,cv.INTER_CUBIC)
        agree = cv.blur((warped-detail)**2,(7,7))
        alpha = cv.resize(conf,(w,h))/(1+agree/180)
        energy += warped**2*alpha
        total += warped*alpha
        weight += alpha
    clean = total/weight
    # Restore local contrast lost by averaging. Limit compensation in flat regions.
    rms = cv.blur(energy/weight,(13,13))
    retained = cv.blur(clean**2,(13,13))
    clean *= np.clip(np.sqrt((rms+3)/(retained+3)),1,1.19)
    # Only boost supported detail. Bound overshoot on already high contrast contours.
    body += cv.resize(acc/den-offset,(w,h))
    gain = .42+1.30*(1-1/weight)
    enhanced = body+clean+np.clip(gain*clean,-9,9)
    out = base+trust*(enhanced-base)
    return (out+.5).clip(16,235).astype('uint8')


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
    grid = np.indices((h//3,w//3),dtype='f')[::-1].transpose(1,2,0)
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as folder:
        target = Path(folder)/'out.mp4'
        cmd = ['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','yuv420p',
               '-s',f'{w}x{h}','-r',str(rate),'-i','-','-i',str(base),'-map','0:v','-map','1:a?',
               '-c:a','copy','-c:v','libx264','-threads','3','-preset','veryfast','-crf','13',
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
