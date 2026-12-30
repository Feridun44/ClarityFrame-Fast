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
def warp(y,d,strength):
    h,w=y.shape
    p=cv.resize(d,(w,h))*(-strength*w/540)
    p[:,:,0]+=np.arange(w,dtype='f')
    p[:,:,1]+=np.arange(h,dtype='f')[:,None]
    return cv.remap(y,p,None,cv.INTER_LANCZOS4,borderMode=cv.BORDER_REPLICATE)

def adjustment(a,prev,nxt):
    f=offset(a,prev)
    g=offset(a,nxt)
    if f is None or g is None:return None
    acc=f[0]+g[0]
    conf=f[1]*g[1]
    blur=lambda x:cv.blur(x,(15,15))
    smooth=blur(acc*conf[:,:,None])/(blur(conf)[:,:,None]+.01)
    # Suppress speed changes along a pan more than lateral jitter.
    path=g[0]-f[0]
    axis=path/np.sqrt(.04+np.sum(path**2,axis=2,keepdims=True))
    parallel=np.sum(axis*smooth,axis=2,keepdims=True)*axis
    transverse=smooth-parallel
    norm=lambda x:np.sqrt(np.sum(x*x,axis=2))
    magnitude=norm(smooth)
    texture=np.maximum(0,blur(a.astype('f')**2)-blur(a.astype('f'))**2)
    support=np.minimum(1,blur(conf)*2)*np.minimum(1,.55+texture/90)
    speed=norm(path)*.5
    lateral=np.clip(norm(transverse)/(.02+magnitude)*2,0,1)
    # Coherent changes along the camera path often represent deliberate acceleration.
    u,v=[flow[0][::6,::6].mean((0,1)) for flow in (f,g)]
    direction=u-v
    change=u+v
    coherence=abs(np.dot(direction,change))/(np.linalg.norm(direction)*np.linalg.norm(change)+.001)
    pan=np.clip((coherence-.86)/.10,0,1)*np.clip(np.linalg.norm(direction)-1,0,1)
    gain=(.18+.18*np.clip(speed/1.5,0,1))*(.98+.02*lateral)*(1-pan)
    gain*=np.clip(magnitude/.12,0,1)
    # Cap displacement to 1.14 full-resolution pixels.
    return smooth*(support*np.minimum(gain,.57/(.001+magnitude)))[:,:,None]

def correct(item,neighbors):
    y,uv,a=item
    if len(neighbors)!=2:return y,uv
    d=adjustment(a,neighbors[0][2],neighbors[1][2])
    if d is None:return y,uv
    chroma=np.frombuffer(uv,np.uint8).reshape(2,960,540)
    return warp(y,d,1),b''.join(warp(c,d,1).tobytes() for c in chroma)

def process(src,dst):
    cv.setNumThreads(3)
    meta=info(src)
    n=int(meta['nb_frames'])
    if (meta['width'],meta['height'])!=(1080,1920):raise ValueError('Expected 1080x1920')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        enc=['ffmpeg','-v','error','-n','-f','rawvideo','-s','1080x1920','-pix_fmt','yuv420p','-r',meta['r_frame_rate'],'-colorspace','bt709','-color_range','tv','-color_primaries','bt709','-color_trc','bt709','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','3','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709']
        with reader(src) as pipe,sp.Popen(enc+[d/'tmp.mp4'],stdin=sp.PIPE) as pr:
            for start,end in [(0,n)]:
                cache={}
                for i in range(start,end):
                    for k in (i,i+1):
                        if k<end and k not in cache:
                            y,c=plane(pipe,1080,1920)
                            cache[k]=prepare(y,c)
                    item=cache[i]
                    out,uv=correct(item,[cache[j] for j in (i-1,i+1) if j in cache])
                    pr.stdin.write(out.tobytes())
                    pr.stdin.write(uv)
                    cache.pop(i-1,None)
            pr.stdin.close()
            if pr.wait():raise RuntimeError('Encoding error')
        run('-i',d/'tmp.mp4','-i',src,'-map','0:v','-map','1:a?','-c','copy','-movflags','+faststart',dst)
        if info(dst)!=meta:raise ValueError('Timing mismatch')
if __name__=='__main__':
    process(sys.argv[1],sys.argv[2])
