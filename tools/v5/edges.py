import cv2 as cv,numpy as np,csv
from hizli.perceptual_review import common_motion,difference
cv.setNumThreads(2)
for name,start,end,box in [('City',48,76,(560,1060,1040,1380)),('Road',16,100,(140,1430,940,1570)),('Test',0,120,(0,480,1080,1500))]:
    caps=[cv.VideoCapture(name+v+'.mp4') for v in ['Ref','L','M']]
    for c in caps:c.set(1,start)
    x,y,r,b=box
    records=[]
    for i in range(start,end):
        images=[cv.cvtColor(c.read()[1][y:b,x:r],6) for c in caps]
        if i>start:
            pos,mask=common_motion(prev[0],images[0])
            edges=cv.dilate(cv.Canny(prev[0],50,120),np.ones((5,5),np.uint8))
            mask&=edges>0
            if mask.sum()>500 and cv.absdiff(prev[0],images[0]).mean()<32:
                records.append([i,*(np.divide(*difference(a,z,pos,mask)) for a,z in zip(prev[1:],images[1:])),*(cv.Sobel(z,cv.CV_32F,1,0)[mask].std() for z in prev[1:])])
        prev=images
    print(name,len(records),np.mean(records,0))
    np.savetxt(name+'Edges.csv',records,header='frame,edge_error_L,edge_error_M,sobel_L,sobel_M',delimiter=',')
