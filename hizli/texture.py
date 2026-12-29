"""Three-frame, two-times luminance residual generator."""
import torch
from torch import nn
from torch.nn import functional as F


class Refinement(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(24,48,3,padding=1), nn.LeakyReLU(.1),
                                 nn.Conv2d(48,24,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class Texture(nn.Module):
    def __init__(self):
        super().__init__()
        self.extra = nn.Sequential()
        self.body = nn.Sequential(
            nn.Conv2d(7, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.LeakyReLU(.1),
            nn.Conv2d(24, 24, 3, padding=1), nn.LeakyReLU(.1),
            nn.Conv2d(24, 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.body[-2].weight)
        nn.init.zeros_(self.body[-2].bias)

    def forward(self, x):
        y = x[:, :1]
        fine = y - F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
        wide = y - F.avg_pool2d(y, 7, 1, 3, count_include_pad=False)
        signal = torch.cat((x, fine*6, wide*4), 1)
        gate = (F.avg_pool2d(wide.abs(), 5, 1, 2, count_include_pad=False)*30).clamp(0,1)
        base = F.interpolate(y, scale_factor=2, mode='bilinear', align_corners=False)
        if len(self.extra):
            result = self.body[-2:](self.extra(self.body[:-2](signal)))
        else:
            result = self.body(signal)
        return base + .32 * F.interpolate(gate, scale_factor=2, mode='nearest') * result.tanh()


def load_texture(path, device):
    model = Texture()
    state = torch.load(path, weights_only=True, map_location='cpu')
    model.extra = nn.Sequential(*(Refinement() for _ in range(state.get('depth',0))))
    model.load_state_dict(state['model'])
    return model.eval().to(device, memory_format=torch.channels_last)


@torch.inference_mode()
def predict(model, x):
    import numpy as np
    h,w = x.shape[1:]
    padded = np.pad(x, ((0,0),(8,8),(8,8)), mode='reflect')
    t = torch.from_numpy(padded[None]).to(next(model.parameters()).device)
    y = model(t)[0,0,16:16+2*h,16:16+2*w]
    return y.cpu().numpy()*128 + 128


def restore_texture(inputs, renders, model):
    """Use only predicted detail. Keep the base renderer's color and broad lighting."""
    import cv2 as cv
    import numpy as np
    from hizli.anim2 import features
    def rgb(frame):
        return cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    it = (rgb(a) for a in inputs)
    before, center = None, next(it, None)
    for high in renders:
        if center is None:
            raise ValueError('Missing input frame')
        after = next(it, None)
        pred = predict(model, features(before,center,after))
        h,w = high.shape[:2]
        y = cv.resize(cv.cvtColor(high,cv.COLOR_BGR2GRAY),pred.shape[::-1],
                      interpolation=cv.INTER_AREA).astype(np.float32)
        # Keep broad lighting intact. Normalize the predicted band against the
        # renderer so low-energy model outputs do not wash away visible texture.
        a = y - cv.GaussianBlur(y,(0,0),2.2)
        b = pred - cv.GaussianBlur(pred,(0,0),2.2)
        def rms(t):
            return np.sqrt(cv.blur(t*t,(9,9))+4)
        target = rms(a)
        adjusted = b * np.clip(target/rms(b), .85, 1.65)
        agreement = cv.blur(a*adjusted,(9,9)) / (target*rms(adjusted))
        trust = np.clip((agreement-.25)*1.8,0,1)
        # Favor corroborated detail. Preserve sign near saturated contours.
        fine = adjusted - a
        mix = np.where(a*fine >= 0, .52, .18).astype(np.float32)
        delta = mix*trust*fine/(1+np.square(fine/26))
        lift = cv.resize(delta,(w,h),interpolation=cv.INTER_CUBIC)
        yield cv.add(high,cv.cvtColor(lift,cv.COLOR_GRAY2BGR),dtype=cv.CV_8U)
        before,center = center,after
    if center is not None:
        raise ValueError('Missing rendered frame')
