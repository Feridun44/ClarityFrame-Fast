"""Optional CPU finishing pass. The inputs are aligned generated and conservative shots."""
import cv2 as cv
import numpy as np


def prepare(src, synth):
    if (src.shape != synth.shape or src.ndim != 3 or src.shape[-1]!=3 or
            src.dtype!=np.uint8 or synth.dtype!=np.uint8):
        raise ValueError('Expected equal sized BGR8 images')
    gray=lambda a:cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('f')
    guide,y=gray(src),gray(synth)
    blur=lambda a,s:cv.GaussianBlur(a,(0,0),s)
    # Keep the conservative low frequencies and limit changes near displaced contours.
    mid=blur(y,2)
    low=blur(mid,5)
    stable=blur(guide,5)
    agree=np.exp(-cv.blur(abs(low-stable),(11,11))/18)
    contour=cv.blur(abs(guide-stable),(9,9))
    gain=agree/(1+(contour/11)**2)
    detail=(y-mid)*(1+1.05*gain) + (mid-low)*(.4+.6*agree)
    residual=detail+.25*(low-stable)-(guide-stable)
    return src, guide, residual*(.35+.65*agree)


def finish(center, neighbours):
    src,guide,residual=center
    h,w=guide.shape
    if not neighbours or min(h,w)<64:
        delta=residual
    else:
        grid=np.indices((h,w),dtype='f')[::-1].transpose(1,2,0)
        def small(a):
            return cv.resize(a,(w//2,h//2),interpolation=cv.INTER_AREA).astype('uint8')
        a=small(guide)
        total,weight=residual.copy(),np.ones_like(guide)
        for _,other,d in neighbours:
            b=small(other)
            if cv.absdiff(a,b).mean()>18:
                continue
            f=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST).calc(a,b,None)
            p=grid+cv.resize(f,(w,h))*np.float32([w/a.shape[1],h/a.shape[0]])
            inside=((p[...,0]>=1)&(p[...,0]<w-2)&(p[...,1]>=1)&(p[...,1]<h-2))
            warp=lambda t:cv.remap(t,p,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
            moved=warp(d)
            energy=cv.blur((guide-warp(other))**2/64+(residual-moved)**2/225,(7,7))
            confidence=inside*np.exp(-energy)
            total+=confidence*moved
            weight+=confidence
        delta=total/weight
    return (src.astype('f')+delta[...,None]+.5).clip(0,255).astype('uint8')


def enhance(source,generated):
    prev=cur=None
    for src,image in zip(source,generated,strict=True):
        nxt=prepare(src,image)
        if cur is not None:
            yield finish(cur,[nxt] if prev is None else [prev,nxt])
        prev,cur=cur,nxt
    if cur is not None:
        yield finish(cur,[] if prev is None else [prev])


def render(source, generated, output, start, count):
    """Render a frozen 30 fps 1080p shot for comparison, without audio."""
    import subprocess
    def decode(path,offset):
        video=cv.VideoCapture(str(path))
        try:
            if abs(video.get(cv.CAP_PROP_FPS)-30)>.01 or not video.set(cv.CAP_PROP_POS_FRAMES,offset):
                raise ValueError('Expected seekable 30 fps input')
            for _ in range(count):
                ok,frame=video.read()
                if not ok or frame.shape!=(1920,1080,3):
                    raise ValueError('Missing 1080x1920 frame')
                yield frame
        finally:
            video.release()
    cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1080x1920','-r','30','-i','-',
         '-vf','scale=out_color_matrix=bt709,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709',
         '-c:v','libx264','-threads','2','-preset','fast','-crf','14',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for frame in enhance(decode(source,start),decode(generated,0)):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Cannot encode result')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','generated','output'):
        parser.add_argument(name)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,required=True)
    options = parser.parse_args()
    if options.start < 0 or options.count <= 0:
        parser.error('Expected non-negative start and positive count')
    cv.setNumThreads(1)
    render(options.baseline,options.generated,options.output,options.start,options.count)
