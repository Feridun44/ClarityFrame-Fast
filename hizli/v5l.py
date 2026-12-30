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
    return smooth*(support*np.minimum(gain,.57/(.001+magnitude)))[:,:,None],path*.5,conf

def strokes(a):
    # Opposing edges across a compact bright or dark stroke.
    k=cv.getStructuringElement(cv.MORPH_RECT,(11,11))
    bright=cv.morphologyEx(a,cv.MORPH_TOPHAT,k)
    dark=cv.morphologyEx(a,cv.MORPH_BLACKHAT,k)
    response=cv.max(bright,dark)
    peak=cv.dilate(response,np.ones((7,7),np.uint8))
    density=cv.blur((response>36).astype('f'),(25,13))
    return cv.GaussianBlur(np.clip((peak.astype('f')-28)/70,0,1)*np.clip(density*9,0,1),(9,9),2)

def blur_profile(x):
    sm=cv.GaussianBlur(x.astype('f'),(9,1),2)
    deriv=np.diff(sm,n=2,axis=1)
    spec=np.fft.rfft(deriv,axis=1)
    ac=np.fft.irfft((abs(spec)**2).sum(0))
    # A box exposure leaves paired, opposing derivative peaks.
    if ac[0]<1:return 0,0.
    lag=12+int(ac[12:36].argmin())
    return 4*((lag+3)//4)+1,float(-ac[lag]/ac[0])

def long_exposure(y):
    axes=[blur_profile(y[::4]),blur_profile(y[:,::4].T)]
    axis=int(axes[1][1]>axes[0][1])
    w,confidence=axes[axis]
    if confidence<.36:return None
    kernel=np.zeros(128)
    kernel[:w]=1/w
    h=np.fft.fft(np.roll(kernel,-(w//2)))
    inv=np.fft.fftshift(np.fft.ifft(h.conj()/(abs(h)**2+.006)).real)[14:115]
    inv/=inv.sum()
    z=cv.filter2D(y,cv.CV_32F,inv[:,None] if axis else inv[None,:])
    bound=np.ones((w+10,w+10),np.uint8)
    lo=cv.erode(y,bound)
    hi=cv.dilate(y,bound)
    mix=np.clip((confidence-.36)/.075,0,1)
    return np.clip(y+mix*(z-y)+.5,lo,hi).astype('uint8')

def temporal(x,neighbors):
    # Clip corrections to the centre frame to avoid ghost text at cuts.
    aligned=[]
    for _,_,b in neighbors:
        if cv.absdiff(x,b).mean()>24:continue
        p,valid=common_motion(x,b)
        other=cv.remap(b,p,None,cv.INTER_CUBIC)
        err=cv.absdiff(other,x)
        if valid.mean()<.55 or np.median(err[valid])>12:continue
        aligned.append(np.where(valid,other,x).astype('f'))
    if len(aligned)<2:return np.zeros_like(x,dtype='f')
    center=x.astype('f')
    lo=np.minimum(*aligned)
    hi=np.maximum(*aligned)
    median=np.clip(center,lo,hi)
    corr=median-center
    return np.clip(corr,-10,10)*(.85/(1+(corr/19)**2))

def sharpen(y,a,mask,flow,neighbors=()):
    recovered=long_exposure(y)
    if recovered is not None:return recovered
    # Estimate blur anisotropy from the widths of local edges in both axes.
    x=a.astype('f')
    speed=np.linalg.norm(flow,axis=2)
    def width(axis):
        grad=np.abs(cv.Sobel(x,cv.CV_32F,1-axis,axis,ksize=1))
        return cv.blur(grad,(41,31))/(cv.blur(np.abs(cv.Sobel(grad,cv.CV_32F,1-axis,axis,ksize=1)),(41,31))+.5)
    anisotropy=np.clip((width(0)-width(1))*1.8,-1,1)
    horizontal=np.clip(anisotropy,0,1)
    vertical=np.clip(-anisotropy,0,1)
    # Constrained back-projection. No OCR text is painted into the output.
    lo=cv.erode(x,np.ones((11,11),np.uint8))
    hi=cv.dilate(x,np.ones((11,11),np.uint8))
    z=x.copy()
    for _ in range(5):
        sim=cv.GaussianBlur(z,(5,5),.85)
        sim+=horizontal*(cv.blur(z,(5,1))-sim)+vertical*(cv.blur(z,(1,5))-sim)
        z=np.clip(z+.95*(x-sim),lo,hi)
    support=cv.GaussianBlur(cv.dilate(mask,np.ones((9,9),np.uint8)),(9,9),2)
    strength=.035+.032*np.minimum(1,speed/4)+.21*support**2
    delta=np.clip((z-x)*strength,-4-19*support,4+19*support)+temporal(a,neighbors)
    out=y.astype('f')+cv.resize(delta,(y.shape[1],y.shape[0]),interpolation=cv.INTER_CUBIC)
    kernel=np.ones((17,17),np.uint8)
    return np.clip(out+.5,cv.erode(y,kernel),cv.dilate(y,kernel)).astype('uint8')

def correct(item,neighbors):
    y,uv,a=item
    mask=strokes(a)
    result=None if len(neighbors)!=2 else adjustment(a,neighbors[0][2],neighbors[1][2])
    if result is None:return sharpen(y,a,mask,np.zeros_like(grid)),uv
    d,flow,conf=result
    # Prefer a coherent shift across a whole word over local stroke bending.
    line=cv.blur(d,(25,9))
    lock=mask[:,:,None]
    d=(d*(1-lock)+line*lock)*np.minimum(1,cv.blur(conf,(7,7))*3)[:,:,None]
    out=sharpen(y,a,mask,flow,neighbors)
    chroma=np.frombuffer(uv,np.uint8).reshape(2,960,540)
    return warp(out,d,1),b''.join(warp(c,d,1).tobytes() for c in chroma)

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
