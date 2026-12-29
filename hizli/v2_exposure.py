"""Local shutter experiment, fixed ClarityFrame baseline, 3x BGR crops."""
from pathlib import Path
import cv2 as cv
import numpy as np
from hizli.v2_bench import clip, TEST
from hizli.v2 import gray, blur
from hizli.maximum import maximum

ROOT = Path('veri/v2poz')
TRAIN = (1,2,3,4,8,9,10,11,12,13,14,16)


def shutter(dx,dy):
    """Constant velocity shutter integral with bilinear sampling."""
    n = int(np.ceil(np.hypot(dx,dy)/2))+1
    kernel = np.zeros((2*n+1,2*n+1),'f')
    for t in np.linspace(-.5,.5,81):
        x,y = n+t*dx,n+t*dy
        i,j = int(x),int(y)
        kernel[j:j+2,i:i+2] += np.outer([1-y+j,y-j],[1-x+i,x-i])
    return kernel/kernel.sum()


def cache():
    assert not set(TEST).intersection(TRAIN)
    for i,k in enumerate(TRAIN):
        low,high = clip(k,12,'egitim')
        for j in range(3):
            path = ROOT/f'train{k}-{j}.npz'
            if path.exists():
                continue
            angle = np.pi*((i*5+3*j)%12)/12
            length = [0,3.5+i%3*.5,4.25+i%4*.5][j]
            v = length*np.array([np.cos(angle),np.sin(angle)])
            x = np.stack([cv.filter2D(a,-1,shutter(*v)) for a in low])
            base = np.stack([cv.resize(a,(384,384),interpolation=cv.INTER_AREA)
                             for a in maximum(iter(x),local_peak=True)])
            assert base.shape == high.shape
            np.savez(path,low=x,base=base,v=v)
            print(path,flush=True)


def spectrum(low):
    y = np.stack([gray(x) for x in low])
    taper = np.outer(np.hanning(128),np.hanning(128)).astype('f')
    amp = np.abs(np.fft.rfft2((y-y.mean((1,2),keepdims=True))*taper))
    return np.log(np.maximum(amp.mean(0),30))


def profile(a):
    y,x = np.ogrid[:128,:65]
    r = np.hypot(np.minimum(y,128-y),x)
    b = a[(r>9)&(r<57)]
    return np.clip(b-np.median(b),-3,3)


def bank():
    baseline = np.mean([spectrum(np.load(ROOT/f'train{k}-0.npz')['low']) for k in TRAIN],0)
    vectors = [[0.,0.]]
    for angle in np.arange(36)*np.pi/36:
        for length in np.arange(2,7,.25):
            vectors.append([length*np.cos(angle),length*np.sin(angle)])
    signatures = []
    for v in vectors:
        h = np.abs(np.fft.rfft2(shutter(*v),s=(128,128),axes=(0,1)))
        signatures.append(profile(np.log(np.maximum(h,.065))))
    return baseline,np.float32(vectors),np.float32(signatures)


def estimate(low,model):
    baseline,vectors,signatures = model
    x = profile(spectrum(low)-baseline)
    errors = np.mean(np.abs(signatures-x),axis=1)
    best = errors.argmin()
    confidence = 1-errors[best]/max(errors[0],1e-6)
    return vectors[best] if confidence>.12 else vectors[0]


def features(a,b,v):
    # Reflect outside the frame before inverting the shutter transfer function.
    y = gray(a)
    z = gray(b)
    padded = np.pad(y,16,mode='reflect')
    spec = np.fft.rfft2(padded)
    kernel = shutter(*v)
    h = np.zeros_like(padded)
    n = len(kernel)//2
    h[:len(kernel),:len(kernel)] = kernel
    h = np.fft.rfft2(np.roll(h,(-n,-n),(0,1))).real
    def up(x):
        return cv.resize(x,z.shape[::-1],interpolation=cv.INTER_CUBIC)
    residual = up(y)-z
    layers = [residual,z-blur(z,1),z-blur(z,2),z-blur(z,4)]
    for reg in (.15,.02,.003,.0005):
        inv = (h+reg)/(h*h+reg)
        rec = np.fft.irfft2(spec*(inv-1))[16:-16,16:-16].astype('f')
        layers.append(up(rec))
    return np.stack(layers,-1)


def fit():
    # Train a luminance residual directly against the fixed maximum output.
    xx = np.eye(8)*1e5
    xy = np.zeros(8)
    for k in TRAIN:
        high = clip(k,12,'egitim')[1]
        for j in (1,2):
            with np.load(ROOT/f'train{k}-{j}.npz') as data:
                for a,b,target in zip(data['low'],data['base'],high,strict=True):
                    x = features(a,b,data['v']).reshape(-1,8)[::13].astype('d')
                    y = (gray(target)-gray(b)).ravel()[::13]
                    xx += x.T@x
                    xy += x.T@y
    return np.linalg.solve(xx,xy).astype('f')


def restore(low,base,model,weights):
    v = estimate(low,model)
    if not np.any(v):
        return base.copy(),v
    out = []
    for a,b in zip(low,base,strict=True):
        d = features(a,b,v)@weights
        out.append(np.clip(np.rint(b+np.clip(d,-48,48)[...,None]),0,255).astype('uint8'))
    return np.stack(out),v


def stabilize(frames):
    """Fuse aligned neighbours only where the restored images agree."""
    from hizli.v2 import grid, warp
    ys = [gray(x) for x in frames]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    result = []
    for i,y in enumerate(ys):
        acc = np.zeros_like(y)
        weight = np.ones_like(y)
        for j in (i-2,i-1,i+1,i+2):
            if not 0<=j<len(ys) or np.abs(y-ys[j]).mean()>36:
                continue
            f = dis.calc(y.astype('uint8'),ys[j].astype('uint8'),None)
            pos = grid(y.shape)+f
            delta = warp(ys[j],pos)-y
            w = np.exp(-blur(delta**2,1.4)/250)/(abs(i-j)**.5)
            acc += w*delta
            weight += w
        result.append(np.clip(np.rint(frames[i]+(acc/weight)[...,None]),0,255).astype('uint8'))
    return np.stack(result)


if __name__=='__main__':
    cv.setNumThreads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    cache()
