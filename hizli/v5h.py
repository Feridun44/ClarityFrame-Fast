import cv2 as cv, numpy as np

def repair(i, frames, strength=1.0):
    if not 305<=i<=312:
        return frames[i]
    y=frames[i]
    h,w=y.shape
    def small(a):
        return cv.resize(a,(w//2,h//2),interpolation=cv.INTER_AREA)
    a=small(y)
    x=a.astype('f')
    band=x-cv.GaussianBlur(x,(0,0),2.4)
    grid=np.indices(a.shape,dtype='f')[::-1].transpose(1,2,0)
    acc=band.copy()
    den=np.ones_like(acc)
    for j in [i-1,i+1,i-2,i+2]:
        b=small(frames[j])
        from hizli.perceptual_review import common_motion
        p,valid=common_motion(a,b)
        err=(~valid).astype('f')
        d=cv.absdiff(a,cv.remap(b,p,None,cv.INTER_LINEAR)).astype('f')
        ok=(err<1)&(d<31)&(p[...,0]>1)&(p[...,1]>1)&(p[...,0]<w//2-2)&(p[...,1]<h//2-2)
        z=b.astype('f')
        v=cv.remap(z-cv.GaussianBlur(z,(0,0),2.4),p,None,cv.INTER_CUBIC)
        weight=(1 if abs(j-i)==1 else .12)*ok.astype('f')/(1+err+(d/26)**2)
        acc+=weight*v
        den+=weight
    clean=acc/den
    rms=lambda u: cv.blur(u*u,(17,17))
    gain=np.clip(np.sqrt((rms(band)+4)/(rms(clean)+4)),1,1.36)
    high=clean-cv.GaussianBlur(clean,(0,0),1)
    delta=clean-band+np.minimum(1,(den-1)*2)*(clean*(gain-1)+.05*high)
    scale=min(1,(i-304)*.5,(313-i)*.5)*strength*(1.25 if i in (309,310) else 1)
    return np.clip(y+scale*cv.resize(np.clip(delta,-10,10),(w,h),interpolation=cv.INTER_CUBIC)+.5,16,235).astype('uint8')
