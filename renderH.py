import subprocess as sp,sys,tempfile
from pathlib import Path
from hizli.v5h import repair,cv
from hizli.v5g import reader,plane,inspect
cv.setNumThreads(3)
source,out=map(Path,sys.argv[1:])
if inspect(source)!=(1080,1920,30,421): raise ValueError('Expected V5G')
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    def run(*args):sp.run(['ffmpeg','-v','error','-n',*args],check=True)
    run('-i',source,'-an','-c:v','copy','-f','segment','-segment_frames','201,321','-reset_timestamps','1',d/'s%d.mp4')
    for i,n in enumerate([201,120,100]):
        count=sp.check_output(['ffprobe','-v','error','-show_entries','stream=nb_frames','-of','csv=p=0',d/f's{i}.mp4'])
        if int(count)!=n: raise ValueError('Unexpected keyframes')
    with reader(d/'s1.mp4') as pipe, (d/'raw').open('wb') as f:
        cache={}
        for i in range(201,321):
            y,uv=plane(pipe,1080,1920)
            if 303<=i<=314:
                cache[i]=(y,uv)
                if i<314:continue
                frames={k:v[0] for k,v in cache.items()}
                for j in cache:
                    f.write(repair(j,frames).tobytes())
                    f.write(cache[j][1])
            else:
                f.write(y.tobytes())
                f.write(uv)
    run('-f','rawvideo','-pix_fmt','yuv420p','-s','1080x1920','-r','30','-i',d/'raw','-c:v','libx264','-preset','veryfast','-threads','4','-qp','1','-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',d/'fixed.mp4')
    (d/'list').write_text('file s0.mp4\nduration 6.7\nfile fixed.mp4\nduration 4.0\nfile s2.mp4\n')
    run('-f','concat','-i',d/'list','-i',source,'-map','0:v','-map','1:a','-c','copy','-movflags','+faststart',out)
    print(inspect(out))
