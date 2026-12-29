"""Local scene selection for Maximum Quality. Frames are BGR uint8."""
import json
from collections import deque
from itertools import chain, groupby, islice, tee

import cv2 as cv
import numpy as np

from engine import FAST_MODEL, AUTO_MODEL, HERE, TEXTURE_MODEL
from hizli.texture import load_texture, restore_texture
from hizli.exposure_fit import basis, motion_gate
from hizli.akis import akis_bul, KESME
from hizli.anim2 import restore
from hizli.temporal_clean import clean, measure
from hizli.detail9 import gan
from hizli.infer import buyut, yukle

ANIME = 'realesr-animevideov3'
EXPOSURE = json.loads((HERE / 'models/exposure.json').read_text())


def gray(frame):
    return cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


def scenes(images):
    """Keep hard cuts and confirm local change spikes with optical flow."""
    past = deque(maxlen=4)
    pending = deque()
    last = hist = before = None
    key, gap = 0, 6

    def emit():
        nonlocal key, gap, before
        image, change, hard = pending.popleft()
        near = [*past, *(v for _, v, _ in pending)]
        cut = hard
        if (not cut and before is not None and gap >= 6 and change > 12
                and near and change > 3 * np.median(near) + 4):
            def view(frame):
                scale = 240 / min(frame.shape[:2])
                small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                return cv.cvtColor(small, cv.COLOR_BGR2RGB)
            cut = akis_bul(view(image), view(before))[0, 0, 0] == KESME
        if cut:
            key += 1
            gap = 0
        past.append(change)
        gap += 1
        before = image
        return key, image

    for image in images:
        thumb = cv.resize(image, (80, 56), interpolation=cv.INTER_AREA)
        current = cv.calcHist([thumb], [0,1,2], None, [8]*3, [0,256]*3)
        change, hard = 0., False
        if last is not None:
            change = cv.absdiff(thumb, last).mean()
            distance = cv.compareHist(current, hist, cv.HISTCMP_BHATTACHARYYA)
            hard = change > 76 or (distance > .57 and change > 31)
        pending.append((image, change, hard))
        last, hist = thumb, current
        if len(pending) > 4:
            yield emit()
    while pending:
        yield emit()


def strokes(y):
    """Paired narrow light/dark strokes. No OCR or character synthesis."""
    kernel = np.ones((7, 7), np.uint8)
    contrast = cv.max(cv.morphologyEx(y, cv.MORPH_TOPHAT, kernel),
                      cv.morphologyEx(y, cv.MORPH_BLACKHAT, kernel))
    ink = np.clip((contrast.astype(np.float32)-20)/65, 0, 1)
    return cv.GaussianBlur(cv.dilate(ink, np.ones((3,3),np.uint8)), (0,0), 1.1)


def profile(samples):
    small = np.vstack([cv.resize(a, (128,96), interpolation=cv.INTER_AREA) for a in samples])
    y = gray(small)
    lo, hi = np.percentile(y, [1,99])
    sat = float(np.mean(cv.cvtColor(small, cv.COLOR_BGR2HSV)[...,1]))
    # Avoid amplifying fades, monochrome or intentional low-key lighting.
    gain = 1.
    if 50 < y.mean() < 205 and hi-lo > 38:
        gain += min(.19, max(0., (209-(hi-lo))/310))
    chroma = 1. + (min(.16, max(0., (104-sat)/330)) if 12 < sat < 104 and hi-lo > 38 else 0.)
    noise = float(np.median([measure(a) for a in samples[::3]]))
    return dict(noise=round(noise, 2), contrast=round(float(gain),3), saturation=round(chroma,3),
                pivot=int(y.mean()), strokes=round(float(strokes(y).mean()),3))


def natural(net, dtype, images):
    net.gecmis = (None, None)
    for a in images:
        b = buyut(net, dtype, cv.cvtColor(a, cv.COLOR_BGR2RGB), 'mps')
        yield cv.resize(cv.cvtColor(b, cv.COLOR_RGB2BGR), (4*a.shape[1],4*a.shape[0]),
                        interpolation=cv.INTER_LANCZOS4)
    net.gecmis = (None,None)


def candidate_score(low, high):
    """Reward matched contours, penalize displaced edges and flat-field noise."""
    y = gray(low).astype(np.float32)
    z = gray(high).astype(np.float32)
    back = cv.resize(z, y.shape[::-1], interpolation=cv.INTER_AREA)
    error = np.abs(y-back).mean()
    def gradient(a):
        return cv.magnitude(cv.Sobel(a,cv.CV_32F,1,0), cv.Sobel(a,cv.CV_32F,0,1))
    g = gradient(y)
    edges = cv.resize(gradient(z), y.shape[::-1], interpolation=cv.INTER_AREA)
    strong = g>45
    sharp = np.minimum(edges[strong]*4/(g[strong]+1),1.65).mean() if strong.any() else 1.
    noise = edges[g<9].mean() if (g<9).any() else 0.
    return float(sharp - .029*error - .025*noise)


def choose(samples, net, dtype):
    settings = profile(samples)
    mid = len(samples)//2
    h,w = samples[0].shape[:2]
    # Use the same high-information crop and its neighbors for each trial.
    side = min(144,h,w)
    y = gray(samples[mid])
    power = cv.blur(cv.absdiff(y,cv.GaussianBlur(y,(0,0),2)),(side,side))
    _,_,_,(x0,y0) = cv.minMaxLoc(power)
    x0 = min(max(x0-side//2,0),w-side)
    y0 = min(max(y0-side//2,0),h-side)
    crops = [a[y0:y0+side,x0:x0+side] for a in samples[max(0,mid-1):mid+2]]
    if side < 32:
        return dict(settings, model='anime', scores={})
    outputs = {'natural':list(natural(net,dtype,crops)), 'anime':list(gan(crops,ANIME))}
    scores = {}
    for name, frames in outputs.items():
        score = np.mean([candidate_score(a,b) for a,b in zip(crops,frames)])
        # Penalize texture pumping when the source patch is nearly stationary.
        for i in range(1,len(frames)):
            if cv.absdiff(crops[i-1],crops[i]).mean()<5:
                score -= .012*cv.absdiff(frames[i-1],frames[i]).mean()
        scores[name] = round(float(score),4)
    return dict(settings, model=max(scores,key=scores.get), scores=scores)


def directional(y, flow, grid, trust, ink):
    """Approximate inverse exposure along reliable motion, with a bounded residual."""
    speed, residual = basis(y, flow, grid)
    gain = np.interp(speed, EXPOSURE['speed'], EXPOSURE['gain']).astype(np.float32)
    gate = trust * motion_gate(speed) * (1 - .8 * ink)
    return gate * np.clip(gain * residual, -10, 10)


def enhance(image, previous, settings):
    y = gray(image)
    ink = strokes(y)
    yf = y.astype(np.float32)
    motion = np.zeros_like(yf)
    stable = np.zeros_like(yf)
    recovery = 0.
    if previous is not None and min(y.shape)>=32:
        flow = akis_bul(cv.cvtColor(image,cv.COLOR_BGR2RGB), cv.cvtColor(previous,cv.COLOR_BGR2RGB))
        if flow[0,0,0] != KESME:
            motion = np.clip(cv.magnitude(*cv.split(flow))/12,0,1)
            grid = np.stack(np.indices(y.shape,dtype=np.float32)[::-1],axis=-1)
            aligned = cv.remap(gray(previous), grid+flow, None, cv.INTER_CUBIC,
                               borderMode=cv.BORDER_REPLICATE)
            diff = aligned-yf
            trust = np.exp(-np.square(cv.blur(np.abs(diff),(5,5))/10))
            recovery = directional(yf, flow, grid, trust, ink)
            stable = .32*trust*np.clip(diff,-12,12)*(1-.8*ink)
    fine = yf-cv.GaussianBlur(yf,(0,0),1.15)
    broad = yf-cv.GaussianBlur(yf,(0,0),3.0)
    # Damp sharpening on steep boundaries and preserve the polarity of strokes.
    lift = ((.27+.48*ink+.32*motion)*fine+.24*motion*broad)/(1+(fine/34)**2)
    lift = np.clip(lift + recovery,-18,18)+stable
    pivot = settings['pivot']
    lift += (yf-pivot)*(settings['contrast']-1)*np.minimum(1,np.minimum(yf,255-yf)/32)
    base = image.astype(np.float32)
    out = base+(base-yf[...,None])*(settings['saturation']-1)+lift[...,None]
    return np.clip(np.rint(out),0,255).astype(np.uint8)


def finish(low, high):
    src = cv.resize(low,high.shape[1::-1],interpolation=cv.INTER_LANCZOS4)
    mix = cv.addWeighted(high,.88,src,.12,0)
    sharp = cv.addWeighted(mix,1.28,cv.GaussianBlur(mix,(0,0),1.7),-.28,0)
    # Cap overshoot against the local color range.
    # Allow a small amount of contrast on shallow gradients.
    return cv.max(cv.subtract(cv.erode(mix, None), (3,3,3,0)),
                  cv.min(cv.add(cv.dilate(mix, None), (3,3,3,0)), sharp))


def corrected(images, settings):
    previous = None
    for a in restore(clean(images, settings["noise"]), AUTO_MODEL):
        yield enhance(a, previous, settings)
        previous = a


def lock_detail(frames):
    """Reuse the previous high-frequency band only across reliable matches."""
    prev = history = None
    for frame in frames:
        h, w = frame.shape[:2]
        size = (w//4,h//4)
        rgb = cv.cvtColor(cv.resize(frame,size,interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
        y = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        # Half the output resolution is sufficient for the perceptible flicker band.
        half = (w//2,h//2)
        lum = cv.resize(gray(frame),half,interpolation=cv.INTER_AREA).astype(np.float32)
        band = lum-cv.GaussianBlur(lum,(0,0),3)
        if prev is not None and min(size) >= 32:
            flow = akis_bul(rgb,prev)
            back = akis_bul(prev,rgb)
            if flow[0,0,0] != KESME and back[0,0,0] != KESME:
                grid = np.stack(np.indices(y.shape,dtype=np.float32)[::-1],axis=-1)
                pos = grid + flow
                cycle = flow + cv.remap(back,pos,None,cv.INTER_LINEAR)
                old = cv.remap(cv.cvtColor(prev,cv.COLOR_RGB2GRAY),pos,None,cv.INTER_LINEAR)
                err = cv.blur(cv.absdiff(old,y).astype(np.float32),(3,3))
                gate = np.exp(-np.square(cycle).sum(2)/4 - np.square(err/18))
                fine = np.stack(np.indices(lum.shape,dtype=np.float32)[::-1],axis=-1)
                warped = cv.remap(history,fine+cv.resize(flow,half)*2,None,
                                  cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
                diff = warped-band
                delta = .69*cv.resize(gate,half)*diff/(1+np.square(diff/22))
                band += delta
                lift = cv.resize(delta,(w,h))
                frame = cv.add(frame,cv.cvtColor(lift,cv.COLOR_GRAY2BGR),dtype=cv.CV_8U)
        prev,history = rgb,band
        yield frame


def render_scene(frames,model,net,dtype):
    if model == 'natural':
        left,right = tee(frames)
        for low, high in zip(left,natural(net,dtype,right)):
            yield finish(low,high)
    else:
        while batch := list(islice(frames,6)):
            for low, high in zip(batch,gan(batch,ANIME)):
                yield finish(low,high)


def maximum(images, *, texture=False, peak=False, local_peak=False):
    if peak not in (False, True, "fixed", "motion"):
        raise ValueError("Unknown peak transfer mode")
    peak = True if local_peak else peak
    if peak:
        from hizli.peak import transfer, learned
        weights = ((.8,.8) if peak == 'fixed' else
                   learned(local_peak, motion=peak == 'motion'))
    net,dtype = yukle(FAST_MODEL,'mps')
    detail = load_texture(TEXTURE_MODEL, "mps") if texture and TEXTURE_MODEL.is_file() else None
    index = 0
    for key, group in groupby(scenes(images),key=lambda item:item[0]):
        raw = (a for _,a in group)
        samples = list(islice(raw,12))
        settings = choose(samples,net,dtype)
        # Preserve original color instead of amplifying contrast before reconstruction.
        settings.update(contrast=1., saturation=1., texture=detail is not None)
        if peak:
            settings['peak'] = 'local' if local_peak else ('global' if peak is True else peak)
        print('scene='+json.dumps(dict(first=index,**settings)),flush=True)
        source = chain(samples,raw)
        if peak:
            source = transfer(source, weights)
        if detail is not None:
            source, guide = tee(source)
        frames = corrected(source,settings)
        restored = render_scene(frames,settings['model'],net,dtype)
        if detail is not None:
            restored = restore_texture(guide,restored,detail)
        for frame in lock_detail(restored):
            yield frame
            index += 1


if __name__ == '__main__':
    import sys
    from pathlib import Path
    from hizli.animation import export
    export(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), auto=True)
