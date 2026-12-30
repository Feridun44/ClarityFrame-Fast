"""Subpixel trajectory smoothing for V5I portrait video."""
from .v5g import reader,plane
from .perceptual_review import common_motion
from .v5i import run,info
import cv2 as cv,numpy as np,sys,subprocess as sp,tempfile
from pathlib import Path

def prepare(y,uv):
    return y,uv,cv.resize(y,(540,960),interpolation=cv.INTER_AREA)

def offset(a,b):
    if cv.absdiff(a,b).mean()>24:return None
    p,valid=common_motion(a,b)
    err=cv.absdiff(a,cv.remap(b,p,None,cv.INTER_LINEAR))
    if valid.mean()<.55 or np.median(err[valid])>12:return None
    return p-grid,valid.astype('f')/(1+(err.astype('f')/14)**2)

grid=np.indices((960,540),dtype='f')[::-1].transpose(1,2,0)
def shift(a,prev,nxt):
    f=offset(a,prev)
    g=offset(a,nxt)
    if f is None or g is None:return None
    acc=f[0]+g[0]
    conf=f[1]*g[1]
    blur=lambda x:cv.blur(x,(15,15))
    smooth=blur(acc*conf[:,:,None])/(blur(conf)[:,:,None]+.01)
    valid=np.minimum(1,blur(conf)*2)
    return smooth*valid[:,:,None]*np.minimum(1,1.8/(.001+np.linalg.norm(smooth,axis=2)))[:,:,None]

def warp(y,d,strength):
    h,w=y.shape
    p=cv.resize(d,(w,h))*(-strength*w/540)
    p[:,:,0]+=np.arange(w,dtype='f')
    p[:,:,1]+=np.arange(h,dtype='f')[:,None]
    return cv.remap(y,p,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REPLICATE)

def envelope(i):
    # Clip-specific safe intervals, with five-frame ramps at either end.
    return max(0,max(min(1,(i-l)/5,(r-i)/5) for l,r in
                    [(38,114),(239,321),(321,357),(378,421)]))

def correct(item,neighbors,original,amount=1):
    y,uv,a=item
    if amount==0 or len(neighbors)!=2:return y,uv
    d=shift(a,neighbors[0][2],neighbors[1][2])
    if d is None:return y,uv
    strength=.32*amount if original else .16
    chroma=np.frombuffer(uv,np.uint8).reshape(2,960,540)
    return warp(y,d,strength),b''.join(warp(c,d,strength).tobytes() for c in chroma)

def process(src,dst,original=False):
    cv.setNumThreads(3)
    meta=info(src)
    n=int(meta['nb_frames'])
    if (meta['width'],meta['height'])!=(1080,1920):raise ValueError('Expected 1080x1920')
    if original and (n!=421 or meta['r_frame_rate']!='30/1'):raise ValueError('Expected V5I original')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        enc=['ffmpeg','-v','error','-n','-f','rawvideo','-s','1080x1920','-pix_fmt','yuv420p','-r',meta['r_frame_rate'],'-colorspace','bt709','-color_range','tv','-color_primaries','bt709','-color_trc','bt709','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','3' if original else '6','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']
        if original:enc+=['-force_key_frames','3.8,6.7,10.7']
        with reader(src) as pipe,sp.Popen(enc+[d/'tmp.mp4'],stdin=sp.PIPE) as pr:
            for start,end in ([(0,114),(114,201),(201,321),(321,n)] if original else [(0,n)]):
                cache={}
                for i in range(start,end):
                    for k in (i,i+1):
                        if k<end and k not in cache:
                            y,c=plane(pipe,1080,1920)
                            cache[k]=prepare(y,c)
                    item=cache[i]
                    out,uv=item[:2] if original and start==114 else correct(item,[cache[j] for j in (i-1,i+1) if j in cache],original,envelope(i) if original else 1)
                    pr.stdin.write(out.tobytes())
                    pr.stdin.write(uv)
                    cache.pop(i-1,None)
            pr.stdin.close()
            if pr.wait():raise RuntimeError('Encoding error')
        if original:
            for prefix,path in [('s',src),('t',d/'tmp.mp4')]:
                run('-i',path,'-an','-c:v','copy','-f','segment','-segment_frames','114,201','-reset_timestamps','1',d/(prefix+'%d.mp4'))
            (d/'list').write_text('file t0.mp4\nduration 3.8\nfile s1.mp4\nduration 2.9\nfile t2.mp4\n')
            video=['-f','concat','-i',d/'list']
        else:video=['-i',d/'tmp.mp4']
        run(*video,'-i',src,'-map','0:v','-map','1:a?','-c','copy','-movflags','+faststart',dst)
        if info(dst)!=meta:raise ValueError('Timing mismatch')
if __name__=='__main__':
    process(sys.argv[1],sys.argv[2],'--original' in sys.argv)
