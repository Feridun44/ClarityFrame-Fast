"""Compare Detail 7 and 8 on held-out moving letters and digits."""
from pathlib import Path
import numpy as np
import torch
from hizli.eval_codes import codes, read, distance
from hizli.detail8 import Detail8, render
from hizli.detay import detay
from hizli.infer import buyut, yukle


def evaluate(count=240, device='mps'):
    net, dtype = yukle(Path('models/detay7.pt'), device)
    extra = Detail8()
    extra.load_state_dict(torch.load('models/detay8.pt', map_location='cpu', weights_only=True))
    extra.eval().to(device, dtype)
    exact = np.zeros(3, int)
    edits = np.zeros(3, int)
    for word, frames in codes('veri/v4/NotoSans.ttf', seed=6062, count=count):
        net.gecmis = (None, None)
        pairs = [(a, detay(a, buyut(net, dtype, a.copy(), device))) for a in frames]
        candidates = [pairs[2][1]] + [list(render(extra, pairs, device, scale))[2] for scale in (False, True)]
        for i, image in enumerate(candidates):
            s = 2 if i==2 else 1
            result = read(image[12*s:84*s])
            exact[i] += result == word
            edits[i] += distance(word, result)
    print('Detail 7, Detail 8, Detail 8 UHD', count, exact, edits)


if __name__ == '__main__':
    evaluate()
