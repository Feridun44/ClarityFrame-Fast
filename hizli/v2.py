"""Experimental V2. BGR frames, LR-pixel displacements, bounded per-shot state."""
from collections import deque
from itertools import islice
import numpy as np
import cv2 as cv
from hizli.v2_geometry import register, dense, reconstruct
from hizli.v3_phase import information

SCALES = (8,16,32,64,128)
WINDOWS = (3,5,7,11,15,25,49)


def gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype('f')


def blur(y,s):
    return cv.GaussianBlur(y,(0,0),s)


def mean(x,k):
    return cv.blur(x,(k,k))


def band(y):
    return y-blur(y,1.5)


def maps(y, scales=SCALES):
    y = np.asarray(y,'f')
    if not np.isfinite(y).all():
        raise ValueError('invalid luminance')
    g = blur(y,.7)
    edge = cv.magnitude(cv.Sobel(g,5,1,0), cv.Sobel(g,5,0,1))/8
    noise = mean(np.abs(y-blur(y,.6))/(1+edge),8)
    high = np.maximum(0,np.abs(band(y))-noise)
    detail = sum(mean(high,k) for k in scales)/len(scales)
    contrast = np.sqrt(np.maximum(mean(y*y,16)-mean(y,16)**2,0))
    sharp = detail/(contrast+5)
    conf = np.clip(contrast/14,0,1)/(1+noise*.22)
    return dict(sharpness=sharp,blur=conf/(1+sharp*8),noise=noise,detail=detail,confidence=conf)


def grid(shape):
    return np.stack(np.indices(shape,dtype='f')[::-1],-1)


def warp(y,p):
    return cv.remap(y,p.astype(np.float32,copy=False),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)


def window(a,b):
    if b is None or min(a.shape)<16:
        return 3
    diff = np.abs(blur(a-b,2)).mean()
    return WINDOWS[int(np.searchsorted([-32,-22,-15,-9,-5,-2],-diff))]


def align(a,b,subpixel=True):
    """Bidirectional local flow with a separate robust camera fit."""
    if min(a.shape)<16 or np.abs(a-b).mean()>65:
        return None
    aa,bb = a.astype('uint8'),b.astype('uint8')
    if np.array_equal(aa,bb):
        return None
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    f = dis.calc(aa,bb,None)
    r = dis.calc(bb,aa,None)
    if subpixel:
        m = register(a,b,'lk')
        if m is not None and np.isfinite(m).all():
            cam = dense(m,a.shape)
            inv = dense(cv.invertAffineTransform(m),a.shape)
            f = np.where(np.linalg.norm(f-cam,axis=2,keepdims=True)<.65,cam,f)
            r = np.where(np.linalg.norm(r-inv,axis=2,keepdims=True)<.65,inv,r)
    else:
        f,r = np.rint(f),np.rint(r)
    p = grid(a.shape)+f
    good = ((p>=0)&(p<=np.array(a.shape[::-1])-1)).all(2)
    cyc = np.square(f+warp(r,p)).sum(2)
    aligned = warp(b,p)
    error = mean(np.abs(blur(a-aligned,1.3)),7)
    trust = good*np.exp(-cyc/1.2-(error/9)**2)
    if trust.mean()<.10:
        return None
    return f,r,aligned,trust,error


def rank(y,refs, *,subpixel=True,top=3,attention=False,scales=SCALES,aligner=None):
    origin = maps(y,scales)
    rows = []
    seen = set()
    for offset,other in refs:
        token = other.tobytes()
        if token in seen:
            continue
        seen.add(token)
        result = (aligner or align)(y,other,subpixel)
        if result is None:
            continue
        f,r,a,trust,error = result
        info = maps(a,scales)
        gain = (info['detail']-origin['detail'])/(origin['detail']+2)
        phase = np.linalg.norm(f-f.round(),axis=2)
        quality = trust*origin['confidence']/(1+info['noise']*.15)
        merit = quality*(.4+gain.clip(-.35,1)+.5*phase)/(1+abs(offset)/22)
        rows.append((offset,other,f,r,a,trust,error,phase,merit,gain))
    if not rows:
        return [], origin
    scores = np.stack([row[8] for row in rows])
    if attention:
        scores *= np.exp(2*(scores-scores.max(0)))
    if len(rows)>top:
        indices = np.argpartition(-scores,top-1,axis=0)[:top]
        mask = np.zeros_like(scores)
        np.put_along_axis(mask,indices,1,0)
        scores *= mask
    chosen = []
    for row,score in zip(rows,scores):
        weight = mean(score,5)*row[5]
        if weight.max()>.01:
            chosen.append((*row,weight))
    return chosen,origin


def planes(y,refs,top=3,subpixel=True,attention=False,scales=SCALES,measure='phase',aligner=None):
    if measure not in ('phase','information','aligned','recoverable','uncertain'):
        raise ValueError(measure)
    rows,info = rank(y,refs,subpixel=subpixel,top=top,attention=attention,scales=scales,aligner=aligner)
    zeros = np.zeros_like(y)
    info.update({name:zeros.copy() for name in ('reference','motion','occlusion','coverage',
                 'diversity','count','error','reliability','flow_x','flow_y')})
    if not rows:
        return info,zeros,[],[],[]
    weights = np.stack([r[-1] for r in rows])
    winner = weights.argmax(0)
    total = weights.sum(0)
    info['coverage'] = total
    info['count'] = (weights>.02).sum(0).astype('f')
    aligned_band = zeros.copy()
    obs,flows,trust = [y],[grid(y.shape)*0],[np.ones_like(y)]
    for j,(off,b,f,r,a,c,e,phase,_,gain,w) in enumerate(rows):
        active = (winner==j)&(total>.03)
        info['reference'][active] = off
        info['flow_x'][active] = f[...,0][active]
        info['flow_y'][active] = f[...,1][active]
        info['occlusion'] = np.maximum(info['occlusion'],1-c)
        info['error'] += w*e
        info['diversity'] += w*phase
        aligned_band += w*np.clip(gain*3,0,1)*(band(a)-band(y))
        obs.append(b)
        flows.append(r)
        trust.append(warp(w,grid(y.shape)+r))
    info['motion'] = np.hypot(info['flow_x'],info['flow_y'])
    info['error'] /= total+.001
    info['diversity'] /= total+.001
    info['reliability'] = np.clip(total,0,1)*np.clip(info['diversity']*3,0,1)
    if measure!='phase':
        # The mean distance to the pixel grid cannot see that frames repeat a phase.
        w = np.stack([r[5]*(r[-1]>.01) for r in rows])
        names = {'information':('diversity',),'aligned':('diversity','alignment')}.get(measure,('recoverable',))
        # Mean registration error per axis for a trust value, measured on known motion.
        sigma = .06+.58*(1-w) if measure=='uncertain' else None
        seen = information(np.stack([r[2] for r in rows]),w,sigma,step=8 if min(y.shape)>=256 else 4,only=names)
        info.update(seen)
        value = seen['recoverable']/.35 if 'recoverable' in seen else seen['diversity']*seen.get('alignment',1)/.6
        info['reliability'] = np.clip(total,0,1)*np.clip(value,0,1)
    return info, np.clip(aligned_band/(.35+total),-12,12), obs,flows,trust


def resize(x,base):
    return cv.resize(x,base.shape[1::-1],interpolation=cv.INTER_LINEAR)


def channels(y,est,info,detail):
    # Distinct mid and fine bands, plus source-supported gradients.
    high = resize(y,est)
    return np.stack([band(est),blur(est,1)-blur(est,3),resize(band(y),est),
                     resize(detail,est),band(high)*resize(info['confidence'],est)],axis=-1)


def fuse(base,y,info,detail,obs,flows,trust,mode,coeff=None):
    est = gray(base)
    if not obs or mode=='A':
        return base.copy()
    z = resize(detail,est)
    if mode=='B':
        z = resize(info['sharpness']*band(y),est)
    if mode in ('E','F','L'):
        # Project LR observations from their native locations, no pre-warping.
        scale = est.shape[0]//y.shape[0]
        if est.shape != tuple(d*scale for d in y.shape):
            raise ValueError('integer scale required')
        rec = reconstruct(est,obs,flows,trust,scale=scale,
                          steps=1 if mode=='E' else 5,prior=.12,tolerance=2)
        rel = resize(info['reliability'],est)
        z += rel*np.clip(rec-est,-8,8)
        info['reconstruction_error'] = np.abs(rec-est)
    if mode in ('G','L') and coeff is not None:
        z += resize(info['reliability'],est)*np.clip(channels(y,est,info,detail)@coeff,-6,6)
    if mode in ('I','L'):
        # Local directional correction requires persistent blur and supported motion.
        u,v = info['flow_x'],info['flow_y']
        length = np.maximum(1,info['motion'])
        offset = np.stack([u/length,v/length],2)*np.minimum(length*.25,2)[...,None]
        g = grid(y.shape)
        smear = (warp(y,g+offset)+warp(y,g-offset))*.5
        gate = info['blur']*np.clip(info['count']/2,0,1)
        gate *= np.clip(1-np.abs(detail)/3,0,1)
        z += resize(np.clip(gate*(y-smear),-5,5),est)
    if mode in ('K','L'):
        hf = band(est)
        evidence = resize(band(y),est)
        z += .16*np.clip(hf,-10,10)*(hf*evidence>0)*resize(info['reliability'],est)
    return np.clip(np.rint(base+np.clip(z,-12,12)[...,None]),0,255).astype('uint8')


def windows(images,radius=24):
    it = iter(images)
    q = deque(islice(it,radius+1))
    i = 0
    while i<len(q):
        yield list(q),i
        if i==radius:
            q.popleft()
        else:
            i+=1
        q.extend(islice(it,1))


class Memory:
    """A per-shot, capped pool of nonconsecutive keyframes."""
    def __init__(self,capacity=3):
        self.bank = deque(maxlen=capacity)

    def add(self,index,y):
        if not self.bank or index-self.bank[-1][0]>=8:
            self.bank.append((index,y.copy()))

    def retrieve(self,index,y,radius):
        for t,other in self.bank:
            if radius<index-t<=96 and np.abs(blur(y-other,3)).mean()<12:
                yield t-index,other


def temporal(image,prev,y,last,aligner=None):
    if prev is None:
        return image
    result = (aligner or align)(y,last)
    if result is None:
        return image
    flow,_,_,trust,_ = result
    scale = image.shape[0]/len(y)
    aligned = warp(band(gray(prev)),grid(image.shape[:2])+resize(flow,image)*scale)
    diff = aligned-band(gray(image))
    delta = .48*resize(trust,image)*diff/(1+(diff/14)**2)
    return np.clip(np.rint(image+delta[...,None]),0,255).astype('uint8')


def refs_for(q,i,radius):
    for sign in (-1,1):
        for d in range(1,radius+1):
            j = i+sign*d
            if not 0<=j<len(q):
                break
            if np.abs(q[j]-q[j-sign]).mean()>36:
                break
            yield j-i,q[j]


def restore(pairs, coeff, mode='L'):
    """Stream synchronized (LR, baseline) BGR crops. Same future context for preview."""
    if mode not in ('D','T','L'):
        raise ValueError(mode)
    if mode=='L' and (np.shape(coeff)!=(5,) or not np.isfinite(coeff).all()):
        raise ValueError("Expected five finite fusion coefficients")
    memory = Memory()
    last = prev = None
    for index,(items,i) in enumerate(windows((gray(a),b) for a,b in pairs)):
        q = [a for a,_ in items]
        y,b = items[i]
        if last is not None and np.abs(y-last).mean()>36:
            memory = Memory()
            last = prev = None
        r = window(y,last)//2
        refs = list(refs_for(q,i,r))
        if mode=='L':
            refs.extend(memory.retrieve(index,y,r))
        args = planes(y,refs,attention=mode=='L')
        image = fuse(b,y,*args,mode,coeff)
        if mode in ('T','L'):
            image = temporal(image,prev,y,last)
        memory.add(index,y)
        last,prev = y,image
        yield image
