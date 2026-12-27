"""Independent synthetic sign test. Requires Pillow, Tesseract (eng) and Noto Sans."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from hizli.infer import buyut, yukle
from hizli.detay import detay
from hizli.degrade import _h264


def distance(a,b):
    last = list(range(len(b)+1))
    for i,c in enumerate(a,1):
        row = [i]
        for j,d in enumerate(b,1):
            row.append(min(last[j]+1,row[-1]+1,last[j-1]+(c!=d)))
        last = row
    return last[-1]


def read(im):
    buf = cv2.imencode('.png',cv2.resize(im,(576,216),interpolation=cv2.INTER_CUBIC))[1]
    cmd = ['tesseract','stdin','stdout','-l','eng','--psm','7','-c',
           'tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789']
    return subprocess.check_output(cmd,input=buf.tobytes(),stderr=subprocess.DEVNULL).decode().strip()


def codes(font, seed=204, count=60):
    rng = np.random.default_rng(seed)
    for i in range(count):
        word = ''.join(rng.choice(list('ABCDEFGHJKLMNPRSTUVWXYZ'),3)) + str(rng.integers(100,1000))
        f = ImageFont.truetype(str(font),[16,20,24,28,32][i%5])
        frames = []
        for t in range(4):
            im = Image.new('RGB',(192,96),'white')
            ImageDraw.Draw(im).text((93+t,48),word,font=f,anchor='mm',fill=(20,25,30))
            frames.append(cv2.resize(np.asarray(im),(64,32),interpolation=cv2.INTER_AREA))
        yield word, _h264(np.stack(frames),'-crf',int(rng.integers(19,33)))


def evaluate(font, versions=(3,4), seed=204, count=60):
    nets = [yukle(Path(f'models/detay{i}.pt'),'mps') for i in versions]
    edits, exact = np.zeros(2,int), np.zeros(2,int)
    for word, frames in codes(font,seed,count):
        result = []
        for i,(net,typ) in enumerate(nets):
            net.gecmis = (None,None)
            for frame in frames:
                y = buyut(net,typ,frame.copy(),'mps')
            pred = read(detay(frame,y)[12:84])
            edits[i] += distance(word,pred)
            exact[i] += pred == word
            result.append(pred)
        print(word,*result,flush=True)
    print(f'edits/{6*count}',edits,f'exact/{count}',exact)


if __name__ == '__main__':
    evaluate(sys.argv[1])
