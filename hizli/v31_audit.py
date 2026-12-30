"""Compare completed renders only, on the same reference grid. FFmpeg Y SSIM."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

SOURCE = Path('veri/v31uzun').resolve()


def measure(name,dst):
    files = [SOURCE/(name+'.mp4'),SOURCE/'gercek-1280x576.mp4']
    for f in files:
        data = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,r_frame_rate,nb_frames,start_time,duration','-of','json',str(f)]))['streams'][0]
        if (data['nb_frames'],data['r_frame_rate'],float(data['start_time']),float(data['duration']))!=('1500','25/1',0.,60.):
            raise ValueError(data)
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(files[0]),
        '-threads','2','-i',str(files[1]),'-filter_complex_threads','2','-filter_complex',
        f'[0:v]scale=1280:576:flags=lanczos,format=yuv420p[a];[a][1:v]ssim=stats_file={name}.txt',
        '-f','null','-'],cwd=dst,check=True)
    lines = (dst/(name+'.txt')).read_text().splitlines()
    if len(lines)!=1500:
        raise ValueError(len(lines))
    return np.array([float(line.split(' Y:')[1].split()[0]) for line in lines])


def audit(dst):
    last = (SOURCE/'durum.txt').read_text().splitlines()[-1]
    if not last.startswith('V3.1 kod 0 '):
        raise RuntimeError(last)
    a,b = [measure(n,dst) for n in ('v3','v31')]
    cuts = sorted({json.loads(s[6:])['first'] for s in (SOURCE/'v31.log').read_text().splitlines()
                   if s.startswith('scene=')}|{0,1500})
    with (dst/'sahneler.csv').open('w',encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['İlk kare','Son kare','Başlangıç sn','V3','V3.1','SSIM farkı'])
        for start,end in zip(cuts,cuts[1:]):
            w.writerow([start,end-1,start/25,a[start:end].mean(),b[start:end].mean(),(b-a)[start:end].mean()])
    print('mean',a.mean(),b.mean(),'gain frames',int((b>a).sum()),'equal',int((a==b).sum()))
    print('best',int(np.argmax(b-a)),'worst',int(np.argmin(b-a)),'segments',len(cuts)-1)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
