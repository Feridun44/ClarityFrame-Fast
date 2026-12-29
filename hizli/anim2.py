"""Three-frame motion deblurring, trained separately from the upscaler."""
import cv2 as cv
import numpy as np
import torch
from torch import nn

from hizli.akis import akis_bul, KESME


class Deblur(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv2d(9,32,3,padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32,32,3,padding=d,dilation=d),
                          nn.LeakyReLU(.1), nn.Conv2d(32,32,3,padding=1))
            for d in (1,2,3,2,1)])
        self.out = nn.Conv2d(32,1,3,padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        y = x[:, :1]
        # Two spatial bands and signed directional gradients expose streaks
        # without forcing the network to learn a high-pass filter from scratch.
        local = torch.nn.functional.avg_pool2d
        blur = local(y,3,1,1,count_include_pad=False)
        wide = local(y,9,1,4,count_include_pad=False)
        gx = (y.roll(1,3)-y.roll(-1,3))*x[:,3:4]
        gy = (y.roll(1,2)-y.roll(-1,2))*x[:,4:5]
        hidden = self.start(torch.cat((x,(y-blur)*8,(y-wide)*4,gx*3,gy*3),1))
        for block in self.blocks:
            hidden = hidden + .25*block(hidden)
        return y + .25*self.out(hidden)


def features(prev, current, after):
    """Luma, two motion-compensated differences and signed velocity."""
    y = cv.cvtColor(current, cv.COLOR_RGB2GRAY).astype(np.float32)
    grid = np.stack(np.indices(y.shape, dtype=np.float32)[::-1], axis=-1)
    channels = [(y-128)/128]
    velocity = np.zeros_like(grid)
    count = np.zeros_like(y)
    for neighbor, sign in ((prev, -1), (after, 1)):
        if neighbor is None or min(y.shape) < 32:
            channels.append(np.zeros_like(y))
            continue
        flow = akis_bul(current, neighbor)
        if flow[0, 0, 0] == KESME:
            channels.append(np.zeros_like(y))
            continue
        pos = grid+flow
        aligned = cv.remap(cv.cvtColor(neighbor, cv.COLOR_RGB2GRAY), pos, None,
                           cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        error = aligned-y
        confidence = np.exp(-np.square(cv.blur(np.abs(error), (5, 5))/22))
        confidence[(pos[..., 0]<0)|(pos[..., 1]<0)|(pos[..., 0]>y.shape[1]-1)|(pos[..., 1]>y.shape[0]-1)] = 0
        channels.append(error*confidence/32)
        velocity += sign*flow*confidence[..., None]
        count += confidence
    velocity /= np.maximum(.5, count)[..., None]
    return np.stack(channels+list(cv.split(np.clip(velocity/24, -1, 1))))


@torch.inference_mode()
def restore(images, weights, device='mps'):
    state = torch.load(weights, map_location='cpu', weights_only=True)
    net = Deblur()
    net.load_state_dict(state['model'])
    net.eval().to(device, memory_format=torch.channels_last)
    it = iter(images)
    frame = next(it, None)
    if frame is None:
        return
    current = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    prev = None
    while True:
        nxt = next(it, None)
        after = cv.cvtColor(nxt, cv.COLOR_BGR2RGB) if nxt is not None else None
        x = features(prev, current, after)
        h, w = frame.shape[:2]
        # Reflect at the image boundaries and keep the working dimensions even.
        padded = np.pad(x, ((0,0),(16,16+h%2),(16,16+w%2)), mode='reflect')
        tensor = torch.from_numpy(padded[None]).to(device, memory_format=torch.channels_last)
        residual = (net(tensor)-tensor[:,:1])[0,0,16:16+h,16:16+w].cpu().numpy()*128
        motion = cv.GaussianBlur(np.hypot(x[3], x[4])*24, (0,0), 1.8)
        alpha = np.clip((motion-0.35)/4,0,1)
        delta = 48*np.tanh(residual/48)*alpha
        yield np.rint(np.clip(frame+delta[...,None],0,255)).astype(np.uint8)
        if nxt is None:
            break
        prev, current, frame = current, after, nxt
