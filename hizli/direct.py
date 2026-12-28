"""Direct 2x luminance reconstruction from aligned frames."""
import torch
from torch import nn
from torch.nn import functional as F
from hizli.texture import Refinement


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Conv2d(1, 4, 3, padding=1, bias=False)
        with torch.no_grad():
            taps = torch.tensor([[.25,.75,0],[0,.75,.25]])
            self.base.weight.copy_(torch.stack([a[:,None]*b for a in taps for b in taps])[:,None])
        self.net = nn.Sequential(nn.Conv2d(7,24,3,padding=1), nn.LeakyReLU(.1),
                                 Refinement(), Refinement(), Refinement(),
                                 nn.Conv2d(24,4,3,padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        y = x[:,:1]
        bands = [(y-F.avg_pool2d(y,k,1,k//2,count_include_pad=False))*4 for k in (3,7)]
        z = torch.cat([x,*bands],1)
        return F.pixel_shuffle(self.base(y)+self.net(z),2)


def blur(batch, axis):
    # Blur aligned luminance and differences together, leaving velocity and HR intact.
    pair = batch[:,:18].reshape(-1,9,48,48)
    kernel = (1,3) if axis else (3,1)
    smooth = F.avg_pool2d(pair[:,:3],kernel,1,(kernel[0]//2,kernel[1]//2),count_include_pad=False)
    pair = torch.cat([.25*pair[:,:3]+.75*smooth,pair[:,3:]],1)
    return torch.cat([pair.reshape(-1,18,48,48),batch[:,18:]],1)


def train(root, out, steps, initial=None):
    from hizli.train_texture import load, metrics
    if out.exists() or steps < 1:
        raise ValueError('Use a fresh output and positive steps')
    torch.manual_seed(708)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Direct().to(device,memory_format=torch.channels_last)
    if initial:
        model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True)['model'])
    from hizli.texture_gan import texture_error, alignment_loss

    def objective(batch):
        stats,y,t = metrics(model,batch,images=True)
        if initial:
            return torch.cat((stats,torch.stack((texture_error(y,t),alignment_loss(y,t)))))
        return stats

    data, val = load(root,'egitim'), load(root,'dogrulama')
    print(device,len(data),len(val),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=.0002 if initial else .0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
    best = float('inf')
    for i in range(steps+1):
        if i%200==0 or i==steps:
            with torch.no_grad():
                stats = sum(objective(b.float().to(device))*len(b)
                            for b in val.split(12))/len(val)
                a,b,c,d = stats[:4].tolist()
                score = a+b+2*c+2*d
                if initial:
                    score += 3*stats[4].item()+.1*stats[5].item()
                print(i,stats.tolist(),score,flush=True)
                if score<best:
                    best = score
                    torch.save(dict(model=model.state_dict(),step=i,metrics=stats.tolist()),out)
        if i==steps:
            break
        x = data[torch.randint(len(data),(8,))].float().to(device)
        if i%4==0:
            x = blur(x,(i//4)%2)
        opt.zero_grad(set_to_none=True)
        stats = objective(x)
        a,b,c,d = stats[:4]
        loss = a+1.5*b+3*c+3*d
        if initial:
            loss = loss+3*stats[4]+.1*stats[5]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        opt.step()
        schedule.step()


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=2400)
    p.add_argument("--initial",type=Path)
    args = p.parse_args()
    train(args.cache,args.out,args.steps,args.initial)
