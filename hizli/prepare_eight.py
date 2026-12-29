"""Build paired edge, text and motion patches using a frozen Detail 7."""
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from hizli.akis import akis_bul
from hizli.infer import yukle
from hizli.detay import detay


def examples(extra, split, rng):
    train = split == 'egitim'
    folders = [Path('veri/klip')/split, Path('veri/klip-4k')/split,
               extra/'klip-yeni/hareket'/split, extra/'klip-yeni/yuz'/split]
    for index, folder in enumerate(folders):
        clips = sorted(folder.glob('*/lr.npy'))
        if not clips:
            raise ValueError(str(folder))
        if not train:
            rng.shuffle(clips)
            clips = clips[:24]
        for path in clips:
            lo = np.load(path, mmap_mode='r')
            hi = np.load(path.with_name('hr.npy'), mmap_mode='r')
            for _ in range(3 if index == 3 else 1):
                t = rng.integers(len(lo)-3)
                # Corners, edges and the interior are sampled explicitly.
                def pos(n):
                    return int(rng.choice([0, n-48, rng.integers(n-47)]))
                y, x = pos(lo.shape[1]), pos(lo.shape[2])
                yield (lo[t:t+4,y:y+48,x:x+48].copy(),
                       hi[t:t+4,3*y:3*y+144,3*x:3*x+144].copy(), index)
    scenes = sorted(folders[0].glob('*/hr.npy'))
    for i in range(560 if train else 80):
        p = scenes[rng.integers(len(scenes))]
        frames = np.load(p, mmap_mode='r')[:4, :144, :144].copy()
        font = ImageFont.truetype('veri/v4/NotoSans.ttf', int(rng.integers(11,34)))
        chars = '01234567890123456789OIŞÜÇĞİÖBRSZK+-=/%!?'
        word = ''.join(rng.choice(list(chars), 4))
        dx, dy = rng.integers(-3,4,2)
        level = 235 if i % 2 else 20
        x0 = [6,72,138][i%3]
        y0 = [20,72,121][i//3%3]
        sigma = rng.uniform(.25,1.65)
        low = []
        for j in range(4):
            im = Image.fromarray(frames[j])
            dr = ImageDraw.Draw(im)
            x, y = x0+j*dx, y0+j*dy
            dr.text((x,y), word, font=font, anchor=['lm','mm','rm'][i%3],
                    fill=(level,)*3,stroke_width=int(i%4==0),stroke_fill=(20,)*3)
            u, v = 62+j*dx, (36 if y0>45 else 95)+j*dy
            dr.line([(u-20,v),(u+20,v)], fill='white',width=2)
            dr.polygon([(u+20,v-6),(u+30,v),(u+20,v+6)],fill='white')
            dr.ellipse((u-36,v-6,u-24,v+6),outline='white',width=2)
            frames[j] = np.asarray(im)
            a = cv2.resize(cv2.GaussianBlur(frames[j],(7,7),sigma),(48,48),interpolation=cv2.INTER_AREA)
            a = np.clip(a+rng.normal(0,1.5,a.shape),0,255).astype('uint8')
            low.append(cv2.imdecode(cv2.imencode('.jpg',a,[1,45+i%45])[1],1))
        yield np.stack(low),frames,4


@torch.no_grad()
def build(extra, split):
    cv2.setNumThreads(1)
    net, _ = yukle('models/detay7.pt','cpu')
    net.to('mps')
    out = []
    group = []
    def flush():
        x, y, tag = zip(*group)
        flows = np.stack([[akis_bul(a,b) for a,b in zip(s,[None,*s])] for s in x])
        v = torch.tensor(np.stack(x),device='mps').permute(0,1,4,2,3).float()/255
        pred = (net(v,torch.tensor(flows,device='mps').permute(0,1,4,2,3))[:,1:]
                .clamp(0,1)*255).round().byte().permute(0,1,3,4,2).cpu().numpy()
        gray = lambda im: cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        for k,s in enumerate(x):
            seq = [gray(detay(a,b)) for a,b in zip(s[1:],pred[k])]
            out.append((np.stack(seq),s[1:],gray(y[k][2]),tag[k]))
        group.clear()
    for sample in examples(extra,split,np.random.default_rng(811 if split=='egitim' else 812)):
        group.append(sample)
        if len(group)==12:
            flush()
            if len(out)%120==0:
                print(split,len(out),flush=True)
    if group:
        flush()
    a,b,c,d = map(np.stack,zip(*out))
    print(split,np.bincount(d))
    np.savez('veri/v8/'+split+'.npz',pred=a,low=b,target=c,tag=d)


if __name__ == '__main__':
    for part in ('dogrulama','egitim'):
        build(Path(sys.argv[1]),part)
