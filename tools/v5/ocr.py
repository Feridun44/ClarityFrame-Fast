import cv2 as cv,numpy as np,subprocess as sp,csv,re
cv.setNumThreads(2)
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a):
        prev,row=row,[i+1]
        for j,y in enumerate(b):
            row.append(min(prev[j+1]+1,row[j]+1,prev[j]+(x!=y)))
    return row[-1]
def read(x):
    s=sp.check_output(['tesseract','stdin','stdout','--psm','7'],input=cv.imencode('.png',x)[1].tobytes(),stderr=sp.DEVNULL)
    return re.sub('[^A-Z0-9]','',s.decode().upper())
if __name__ == '__main__':
    with open('ocr.csv','w') as f:
        wr=csv.writer(f)
        wr.writerow(['version','frame','expected','read','errors'])
        for ver in 'LM':
            cap=cv.VideoCapture('Test'+ver+'.mp4')
            err=total=miss=0
            for i in range(120):
                ok,x=cap.read()
                for y,h,text in [(550,90,'METRO47'),(850,80,'90816253'),(1140,58,'BLOK603'),(1370,42,'57290418')]:
                    patch=cv.cvtColor(x[y-18:y+h+12],6)
                    cols=np.where(patch.max(0)>86)[0]
                    out=read(255-patch[:,max(0,cols[0]-20):cols[-1]+21])
                    e=distance(out,text)
                    err+=e;total+=len(text);miss+=e>0
                    wr.writerow([ver,i,text,out,e])
            print(ver,err,total,miss,flush=True)
