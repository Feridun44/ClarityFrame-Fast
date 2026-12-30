import cv2 as cv,numpy as np,csv
caps=[cv.VideoCapture('Test'+v+'.mp4') for v in ('Ref','L','M')]
def center(a):
 x=np.maximum(a.astype('f')-42,0).sum(0)
 return np.dot(x,np.arange(len(x)))/x.sum()
rows=[]
for i in range(120):
 y=[cv.cvtColor(c.read()[1],6) for c in caps]
 rows.append([[center(x[j:j+height]) for x in y] for j,height in [(530,120),(830,116),(1120,99),(1350,84)]])
a=np.array(rows)
d=a[:,:,1:]-a[:,:,:1]
print('motion error rms',np.sqrt((np.diff(d,axis=0)**2).mean((0,1))))
print('acceleration error rms',np.sqrt((np.diff(d,n=2,axis=0)**2).mean((0,1))))
np.savetxt('track.csv',d.reshape(120,-1),delimiter=',',header='METRO_L,METRO_M,908_L,908_M,BLOK_L,BLOK_M,572_L,572_M')
