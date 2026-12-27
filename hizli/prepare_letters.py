"""Extra moving text on video textures and solid backgrounds. Needs Pillow."""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from hizli.prepare_motion import save_clip


def prepare(fontfile, root):
    rng = np.random.default_rng(503)
    for split, name, count in [('train','egitim',132), ('val','dogrulama',20)]:
        clips = sorted(Path('veri/klip',name).glob('*/hr.npy'))
        for i in range(count):
            clip = np.load(clips[rng.integers(len(clips))], mmap_mode='r')
            symbols = 'ABCDEFGHJKLMNPRSTUVYZ0123456789ÇĞİÖŞÜ'
            rows = []
            for y in range(82, 321, 52):
                size = int(rng.integers(15, 44))
                font = ImageFont.truetype(str(fontfile),size)
                text = ''.join(rng.choice(list(symbols),int(rng.integers(4,10))))
                rows.append((font, y, text.lower() if rng.random() < .35 else text))
            moving = rng.uniform(-1.8,1.8,2)
            seq = []
            for t in range(10):
                im = (Image.fromarray(clip[t]) if i%3 == 0 else
                      Image.new('RGB',(384,384),('#fafafa' if i%3==1 else '#15212d')))
                draw = ImageDraw.Draw(im)
                x0,y0 = np.rint(t*moving).astype(int)
                for font,y,text in rows:
                    draw.text((192+x0,y+y0),text,anchor='mm',font=font,
                              fill='black' if i%3==1 else 'white',
                              stroke_width=int(i%3==0),stroke_fill='black')
                draw.line([(80+x0,320+y0),(150+x0,320+y0)],fill='#f79c29',width=6)
                draw.polygon([(155+x0,320+y0),(137+x0,308+y0),(137+x0,332+y0)],'#f79c29')
                seq.append(np.asarray(im)[48:336,48:336])
            save_clip(root/split/'sign'/f'lines_{i:03}',np.stack(seq),rng)


if __name__ == '__main__':
    prepare(sys.argv[1],Path(sys.argv[2]))
