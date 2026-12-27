"""Local training data generator. Pillow and a user-supplied OFL font are needed."""
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from hizli.prepare_motion import save_clip


def sign(rng, fontfile, val):
    words = ('İZMİR','R17','OTOPARK','BOLU','GİRİŞ','C4','81','YÖN') if val else (
        'ÇIKIŞ','ANKARA','DUR','E80','SOLA','ŞEHİR','METRO','A1','YOL','D100','50','ÖNCE','ÇEVRE','KÖY')
    bg,fg = [(('#12456e','#ffffff')),('#287343','#f8f7f1'),('#e8e6df','#282831'),
             ('#94301d','#ffffff'),('#26242a','#f4e77e')][rng.integers(5)]
    im = Image.new('RGB',(384,384), bg)
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((53,62,331,322),15,outline=fg,width=4)
    for r in range(4):
        font = ImageFont.truetype(str(fontfile),int(rng.integers(17,49)))
        word = str(rng.choice(words)) if rng.random()<.72 else str(rng.integers(100,9999))
        draw.text((192,100+50*r),word,font=font,fill=fg,anchor='mm')
    draw.line([(138,293),(236,293)],fg,5)
    draw.polygon([(236,280),(258,293),(236,306)],fill=fg)
    draw.ellipse((69,273,109,313),outline=fg,width=4)
    draw.polygon([(286,276),(307,309),(265,309)],outline=fg,width=4)
    base = np.array(im)
    ang = rng.uniform(-8,8)
    dx,dy = rng.uniform(-2.4,2.4,2)
    frames = []
    for t in range(12):
        m=cv2.getRotationMatrix2D((192,192),ang+t*.035,1)
        m[:,2] += (dx*t,dy*t)
        frames.append(cv2.warpAffine(base,m,(384,384))[48:336,48:336])
    return np.stack(frames)


if __name__ == '__main__':
    rng = np.random.default_rng(442)
    for i in range(120):
        split = 'val' if i >= 104 else 'train'
        save_clip(Path(sys.argv[2])/split/'sign'/f'sign_{i:03}',sign(rng,sys.argv[1],split=='val'),rng)
