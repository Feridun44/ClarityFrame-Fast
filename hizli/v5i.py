"""Local temporal finishing for portrait 1080p V5H streams."""
from pathlib import Path
import json,subprocess as sp,tempfile,sys
import cv2 as cv,numpy as np
from .v5g import reader,plane
from .perceptual_review import common_motion

def prepare(y,strong=False):
    guide=cv.resize(y,(540,960),interpolation=cv.INTER_AREA)
    x=guide.astype('f')
    return y,guide,x-cv.GaussianBlur(x,(0,0),2.1 if strong else 2.8)

def restore(frame,neighbors,strong=False):
    y,a,band=frame
    total=band.copy()
    den=np.ones_like(total)
    for _,b,other in neighbors:
        if cv.absdiff(a,b).mean()>24:continue
        p,ok=common_motion(a,b)
        err=cv.absdiff(a,cv.remap(b,p,None,cv.INTER_LINEAR)).astype('f')
        if ok.mean()<.45 or np.median(err[ok])>14:continue
        z=cv.remap(other,p,None,cv.INTER_CUBIC)
        # Reject disocclusions and regions with large intensity disagreement.
        weight=(1.28 if strong else 1)*(ok&(err<30)).astype('f')/(1+(err/(27 if strong else 19))**2)
        total+=weight*z
        den+=weight
    clean=total/den
    rms=lambda v:cv.blur(v*v,(15,15))
    gain=np.clip(np.sqrt((rms(band)+6)/(rms(clean)+6)),1,1.18 if strong else 1.32)
    correction=clean-band+(gain-1)*clean*np.minimum(1,(den-1)*2)
    # Limit changes to the lower spatial frequencies.
    delta=cv.GaussianBlur(np.clip(correction,-10,10),(0,0),.33 if strong else .56)
    delta*=np.minimum(1,3*(den-1))
    return np.clip(y+cv.resize(delta,(1080,1920),interpolation=cv.INTER_CUBIC)+.5,16,235).astype('uint8')

def run(*args):
    sp.run(['ffmpeg','-nostdin','-v','error','-n',*args],check=True)

def info(path):
    return json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,r_frame_rate','-of','json',path]))['streams'][0]

def process(src,dst,original=False):
    cv.setNumThreads(3)
    meta=info(src)
    n=int(meta['nb_frames'])
    if (meta['width'],meta['height'])!=(1080,1920):raise ValueError('Expected 1080x1920')
    if original and (n!=421 or meta['r_frame_rate']!='30/1'):raise ValueError('Expected V5H original')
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
                            cache[k]=prepare(y,original),c
                    item,uv=cache[i]
                    out=item[0] if original and start==114 else restore(item,[cache[j][0] for j in (i-1,i+1) if j in cache],original)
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
