"""Motion-conditioned real residual and overlapping local shutter experts."""
import cv2 as cv
import numpy as np
import torch
from hizli.akis import akis_bul, KESME
from hizli.v2 import gray, grid, warp, blur, register, dense
from hizli.v2_direction import descriptor, VECTORS, network
from hizli.v2_exposure import TRAIN, features, stabilize, estimate
from hizli.v2_real import ROOT


def motion(a,b):
    """Claude's multiframe.neighbor consistency test adapted to BGR and bounded support."""
    p,q = [np.ascontiguousarray(x[...,::-1]) for x in (a,b)]
    f,r = akis_bul(p,q),akis_bul(q,p)
    y = gray(a)
    if f[0,0,0]==KESME or r[0,0,0]==KESME:
        return np.zeros_like(f),np.zeros_like(y),np.zeros_like(y)
    pos = grid(y.shape)+f
    cycle = f+warp(r,pos)
    delta = warp(gray(b),pos)-y
    trust = np.exp(-np.square(cycle).sum(2)/.3-np.square(blur(delta,2.5)/6))
    trust *= ((pos>=0)&(pos<np.array(y.shape[::-1])-1)).all(2)
    return f,trust,delta


def real_features(low,base,i):
    a = low[i]
    y,z = gray(a),gray(base[i])
    f,w,d = motion(a,low[i-1 if i else 1])
    m = register(y,gray(low[i-1 if i else 1]),'lk')
    camera = dense(m,y.shape) if m is not None and np.isfinite(m).all() else np.median(f,(0,1))
    obj = np.clip((np.linalg.norm(f-camera,axis=2)-.35)/1.25,0,1)*w
    offset = f*np.minimum(.35,2/(np.linalg.norm(f,axis=2)+.01))[...,None]
    g = grid(y.shape)
    directional = y-.5*(warp(y,g+offset)+warp(y,g-offset))
    def up(x):
        return cv.resize(x,z.shape[::-1],interpolation=cv.INTER_CUBIC)
    mask = up(blur(obj,1))
    bands = [z-blur(z,s) for s in (.8,1.6,3)]
    layers = [up(y)-z,*bands,up(w*d),up(w*directional),mask*bands[1],mask*bands[2]]
    return np.stack(layers,-1),obj


def train_real():
    xx,xy = np.eye(8)*1e5,np.zeros(8)
    for k in TRAIN:
        with np.load(ROOT/f'real{k}.npz') as a:
            low,base,hr = a['low'],a['base'],a['high']
        for i in range(len(low)):
            x = real_features(low,base,i)[0].reshape(-1,8)[::11].astype('d')
            y = (gray(hr[i])-gray(base[i])).ravel()[::11]
            xx += x.T@x
            xy += x.T@y
    np.save(ROOT/'real.npy',np.linalg.solve(xx,xy).astype('f'))


if __name__=='__main__':
    cv.setNumThreads(1)
    train_real()


def load():
    net = network()
    net.load_state_dict(torch.load(ROOT/'direction.pt',weights_only=True,map_location='cpu'))
    with np.load('veri/v2poz/shutter.npz') as d:
        return (net.eval(),np.load(ROOT/'real.npy'),d['weights'],
                (d['baseline'],d['vectors'],d['signatures']))


@torch.no_grad()
def classify(low,net):
    tiles = np.stack([gray(x) for x in low])
    patches = np.lib.stride_tricks.sliding_window_view(tiles,(32,32),axis=(1,2))[:,::16,::16]
    logits = net(torch.from_numpy(descriptor(patches.reshape(-1,32,32))))
    return logits.reshape(len(low),7,7,-1).numpy()


def choose(logits, guarded=True):
    # Axial voting tolerates nearby bins while keeping the no-blur class separate.
    p = torch.from_numpy(logits).softmax(-1).numpy()
    votes = p[...,1:].reshape(*p.shape[:-1],4,18).sum(-2)
    support = votes+np.roll(votes,1,-1)+np.roll(votes,-1,-1)
    labels = p[...,1:].argmax(-1)+1
    if guarded:
        # Require a second local observation with a compatible axial direction.
        angle = support.argmax(-1)
        ok = (support.max(-1)>.88)&(p[...,0]<.04)
        count = np.zeros_like(labels)
        for axis in (-1,-2):
            for step in (-1,1):
                match = np.roll(ok,step,axis)
                boundary = [slice(None)]*match.ndim
                boundary[axis] = 0 if step==1 else -1
                match[tuple(boundary)] = False
                diff = np.abs(angle-np.roll(angle,step,axis))
                count += match & (np.minimum(diff,18-diff)<=2)
        return np.where(ok & (count>=1),labels,0)
    return np.where((support.max(-1)>.67)&(p[...,0]<.12),labels,0)


def restore(low,base,model,guarded=True):
    net,coef,weights,bank = model
    logits = classify(low,net)
    global_v = estimate(low,bank)
    images,objects,labels,gates = [],[],[],[]
    taper = np.outer(np.hanning(96),np.hanning(96)).astype('f')+.01
    for i,(a,b) in enumerate(zip(low,base,strict=True)):
        x,obj = real_features(low,base,i)
        objects.append(obj)
        # Use temporal votes only within the same shot and reduce history on movers.
        near = [j for j in (i-1,i+1) if 0<=j<len(low) and cv.absdiff(a,low[j]).mean()<36]
        local = logits[i]
        if near:
            history = np.mean(logits[near],0)
            trust = cv.resize(blur(obj,5),(7,7))[...,None]
            local = local+.6*(1-trust)*(history-local)
        ids = choose(local,guarded)
        labels.append(ids)
        delta = np.clip(x@coef,-15,15)
        # Only transfer the real residual where local motion supports it.
        gate = np.ones_like(delta)
        if guarded:
            flow,trust,_ = motion(a,low[i-1 if i else 1])
            speed = np.linalg.norm(flow,axis=-1)
            gate = cv.resize(blur(np.clip((speed-1)/3,0,1)*trust,3),delta.shape[::-1])
            delta *= gate
        if np.any(global_v):
            # Use a common PSF only when tiles agree with its orientation.
            vec = VECTORS[choose(local,False)]
            cosine = np.abs(vec@global_v)/(np.linalg.norm(vec,axis=-1)*np.linalg.norm(global_v)+1e-6)
            if (cosine>.91).mean()>.65:
                delta = features(a,b,global_v)@weights
                gate.fill(1)
                ids = np.zeros_like(ids)
        if ids.any():
            acc = np.zeros_like(delta)
            sums = np.zeros_like(delta)
            for u,v in np.ndindex(ids.shape):
                r,c = u*16,v*16
                region = np.s_[r*3:r*3+96,c*3:c*3+96]
                if ids[u,v]:
                    top,left = max(0,r-8),max(0,c-8)
                    bot,right = r+40,c+40
                    patch = features(a[top:bot,left:right],b[3*top:3*bot,3*left:3*right],VECTORS[ids[u,v]])@weights
                    dr,dc = 3*(r-top),3*(c-left)
                    corr = patch[dr:dr+96,dc:dc+96]
                else:
                    corr = delta[region]
                acc[region] += taper*corr
                sums[region] += taper
            delta = acc/sums
            gate = np.maximum(gate,cv.resize((ids>0).astype('f'),delta.shape[::-1]))
        gates.append(gate)
        images.append(np.clip(np.rint(b+np.clip(delta,-48,48)[...,None]),0,255).astype('uint8'))
    images = np.stack(images)
    stable = stabilize(images)
    if guarded:
        mix = np.stack(gates)[...,None]
        stable = np.rint(images+mix*(stable.astype('f')-images)).astype('uint8')
    return stable,np.stack(objects),np.stack(labels)
