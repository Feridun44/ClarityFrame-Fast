import sys,csv
import cv2 as cv
import numpy as np
from hizli.perceptual_review import frames,common_motion,difference
cv.setNumThreads(2)
streams=[frames(f,0,421) for f in sys.argv[1:]]
rows=[]
texture=[]
for i in range(421):
    y=[cv.cvtColor(next(s),cv.COLOR_BGR2GRAY) for s in streams]
    texture.append([np.std(x.astype('f')-cv.GaussianBlur(x.astype('f'),(0,0),2)) for x in y])
    cur=[cv.resize(x,(540,960),interpolation=cv.INTER_AREA) for x in y]
    if i not in (0,114,201,321):
        pos,ok=common_motion(prev[0],cur[0])
        vals=[difference(a,b,pos,ok) for a,b in zip(prev[1:],cur[1:])]
        rows.append([i,*[d/e for d,e in vals]])
    prev=cur
with open('motion5e.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['frame','V5C','V5E'])
    w.writerows(rows)
r=np.array(rows)
for a,b in [(0,421),(114,201)]:
    z=r[(r[:,0]>=a)&(r[:,0]<b),1:]
    print(a,b,'mean',z.mean(0),'p95',np.percentile(z,95,axis=0),'peak',z.max(0),'texture',np.mean(texture[a:b],0))
print(r[r[:,0]==174])
