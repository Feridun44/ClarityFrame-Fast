import cv2 as cv,numpy as np,csv,sys
from hizli.perceptual_review import common_motion,difference
cv.setNumThreads(2)
name=sys.argv[1]
r,a,b=[cv.VideoCapture(x) for x in sys.argv[2:]]
n=int(a.get(cv.CAP_PROP_FRAME_COUNT))
ratio=round(r.get(cv.CAP_PROP_FPS)/a.get(cv.CAP_PROP_FPS))
res=[]; stats=[]
for i in range(n):
    if i and ratio==2:r.grab()
    y=[cv.cvtColor(x.read()[1],cv.COLOR_BGR2GRAY) for x in (r,a,b)]
    if name=='Alp' and 114<=i<201:assert np.array_equal(y[1],y[2])
    cur=[cv.resize(x,(540,960),interpolation=cv.INTER_AREA) for x in y]
    stats.append([cv.PSNR(x,y[0]) for x in y[1:]]+[np.std(x.astype('f')-cv.GaussianBlur(x.astype('f'),(0,0),2)) for x in y[1:]])
    if i and not(name=='Alp' and i in (114,201,321)):
        p,m=common_motion(prev[0],cur[0])
        if m.mean()>.45 and cv.absdiff(prev[0],cur[0]).mean()<32:
            res.append([i,*[np.divide(*difference(u,v,p,m)) for u,v in zip(prev[1:],cur[1:])]])
    prev=cur
with open(name+'.csv','w') as f:
    w=csv.writer(f);w.writerow(['frame','warp_H','warp_I','psnr_H','psnr_I','texture_H','texture_I'])
    d={j:v for j,*v in res}
    for i,s in enumerate(stats):w.writerow([i,*d.get(i,['','']),*s])
z=np.array(res)
print(name,len(z),np.mean(z[:,1:],0),np.mean(stats,0),z[z[:,0]==310],z[:,1:].max(0))
