import sys,csv
import cv2 as cv
import numpy as np
from hizli.perceptual_review import frames,common_motion,difference
cv.setNumThreads(2)
streams=[frames(f,0,421) for f in sys.argv[1:]]
rows=[]
grid=np.indices((960,540),dtype="f")[::-1].transpose(1,2,0)
texture=[]
for i in range(421):
    y=[cv.cvtColor(next(s),cv.COLOR_BGR2GRAY) for s in streams]
    texture.append([np.std(x.astype('f')-cv.GaussianBlur(x.astype('f'),(0,0),2)) for x in y])
    cur=[cv.resize(x,(540,960),interpolation=cv.INTER_AREA) for x in y]
    if i not in (0,114,201,321):
        pos,ok=common_motion(prev[0],cur[0])
        vals=[difference(a,b,pos,ok) for a,b in zip(prev[1:],cur[1:])]
        speed=np.linalg.norm(pos-grid,axis=2)
        mask=ok&(speed>=np.percentile(speed[ok],80))
        edges=[cv.Laplacian(x,cv.CV_32F)[mask] for x in prev]
        rows.append([i,*[d/e for d,e in vals],speed[ok].mean(),*[e.std() for e in edges[1:]],*[np.corrcoef(edges[0],e)[0,1] for e in edges[1:]]])
    prev=cur
with open('motion5h.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['frame','V5G','V5H','speed','edgeG','edgeH','corrG','corrH'])
    w.writerows(rows)
r=np.array(rows)
for a,b in [(0,421),(114,201)]:
    z=r[(r[:,0]>=a)&(r[:,0]<b),1:3]
    print(a,b,'mean',z.mean(0),'p95',np.percentile(z,95,axis=0),'peak',z.max(0),'texture',np.mean(texture[a:b],0))
print(r[ (r[:,0]>=305)&(r[:,0]<=313),:3]); print("fast",r[r[:,3]>=np.percentile(r[:,3],75)].mean(0))
