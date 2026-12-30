"""V5M: stabilize supported fine edges in an existing V5L render."""
from .v5g import reader,plane
from .perceptual_review import common_motion
from .v5i import run,info
import cv2 as cv,numpy as np,sys,subprocess as sp,tempfile
from pathlib import Path


def prepare(y,uv):
    guide=cv.resize(y,(540,960),interpolation=cv.INTER_AREA)
    return y,uv,guide


def row_motion(y,others):
    # Isolated glyph lines against flat backgrounds: estimate one translation
    # per line. Never use OCR or fixed coordinates for restoration.
    rows=np.ptp(y,axis=1)>42
    if rows.mean()>.45:return None
    boundaries=np.flatnonzero(np.diff(np.r_[False,rows,False].astype('i')))
    out=y.copy()
    used=False
    for top,end in boundaries.reshape(-1,2):
        if not 15<=end-top<=155:continue
        lo=max(0,top-6)
        hi=min(y.shape[0],end+6)
        zone=y[lo:hi]
        cols=np.flatnonzero(np.ptp(zone,axis=0)>40)
        if len(cols)<20:continue
        left=max(0,cols[0]-5)
        right=min(y.shape[1],cols[-1]+6)
        crop=zone[:,left:right]
        sums=np.zeros_like(zone,dtype='f')
        weight=sums.copy()
        for other in others:
            x0=max(0,left-48)
            x1=min(y.shape[1],right+48)
            match=cv.matchTemplate(other[lo:hi,x0:x1],crop,cv.TM_CCOEFF_NORMED)[0]
            k=int(match.argmax())
            if match[k]<.94 or k==0 or k==len(match)-1:continue
            slope=match[k-1]-match[k+1]
            curvature=match[k-1]+match[k+1]-2*match[k]
            frac=.5*slope/curvature if curvature<-.0001 else 0
            shift=x0+k-left+frac
            warped=cv.warpAffine(other[lo:hi],np.float32([[1,0,-shift],[0,1,0]]),
                                 (zone.shape[1],zone.shape[0]),flags=cv.INTER_LANCZOS4,borderMode=cv.BORDER_REPLICATE)
            delta=warped.astype('f')-zone
            w=1/(1+(delta/40)**2)
            sums+=delta*w
            weight+=w
        if weight.max()>0:
            used=True
            out[lo:hi]=np.clip(zone+sums/(1.25+weight)+.5,16,235).astype('uint8')
    return out if used else None


def stabilize(item,neighbors):
    y,uv,a=item
    lines=row_motion(y,[b[0] for b in neighbors])
    if lines is not None:return lines,uv
    x=y.astype('f')
    edge=cv.Canny(a,26,64)
    mask=cv.GaussianBlur(cv.dilate(edge,np.ones((7,7),np.uint8)),(7,7),1.4).astype('f')/255
    total=np.zeros_like(x)
    weights=np.zeros_like(x)
    for frame,_,b in neighbors:
        if cv.absdiff(a,b).mean()>24:continue
        p,valid=common_motion(a,b)
        err=cv.absdiff(a,cv.remap(b,p,None,cv.INTER_LINEAR)).astype('f')
        if valid.mean()<.5 or np.median(err[valid])>14:continue
        # A static overlay can disagree with the moving scene behind it.
        stationary=cv.blur(cv.absdiff(a,b).astype('f'),(7,7))+1<cv.blur(err,(7,7))
        pos=cv.resize(p,(1080,1920))*2+.5
        other=cv.remap(frame,pos,None,cv.INTER_CUBIC)
        fixed=cv.resize(stationary.astype('uint8'),(1080,1920),interpolation=cv.INTER_NEAREST)
        other[fixed>0]=frame[fixed>0]
        delta=other.astype('f')-x
        good=cv.resize((mask*valid).astype('f'),(1080,1920))
        w=good/(1+cv.blur(delta*delta,(5,5))/500)
        w[np.abs(delta)>62]=0
        total+=delta*w
        weights+=w
    correction=np.clip(total/(1.25+weights),-19,19)
    return np.clip(x+correction+.5,16,235).astype('uint8'),uv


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
                    out,uv=stabilize(item,[cache[j] for j in (i-1,i+1) if j in cache])
                    pr.stdin.write(out.tobytes())
                    pr.stdin.write(uv)
                    cache.pop(i-1,None)
            pr.stdin.close()
            if pr.wait():raise RuntimeError('Encoding error')
        run('-i',d/'tmp.mp4','-i',src,'-map','0:v','-map','1:a?','-c','copy','-movflags','+faststart',dst)
        if info(dst)!=meta:raise ValueError('Timing mismatch')
if __name__=='__main__':
    process(sys.argv[1],sys.argv[2])
