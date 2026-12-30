"""Experimental CPU bridge to Claude's local Phase 8 modules. No app imports this."""
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
import torch
import hizli
from hizli.v2 import gray
from hizli.v2_geometry import reconstruct
from hizli.v2_guard import protect, load, confidence, guarded_mask
from hizli.v2_guard_data import OLD, ROOT as GUARD, TEST
from hizli.v2_guard_eval import samples

HOME = Path.home()/'ClarityFrame-deneme/hareket'
MODEL = HOME/'faz8/uretken.pt'
ROOT = Path('veri/v2f8')
KEYS = [f'{k}-{kind}' for kind in ('mixed','real','clean','blur') for k in TEST]


def modules():
    # Keep reconstruction on CPU. Never write into the training worktree.
    paths, packages, no_cache = sys.path[:], hizli.__path__[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path.insert(0,str(HOME/'benim'))
        hizli.__path__.append(str(Path.home()/'ClarityFrame-v2/hizli'))
        import birlesim
        import uretken
        birlesim.CZ = 'cpu'
        birlesim.reconstruct = reconstruct
        return birlesim,uretken.Uretken
    finally:
        sys.path[:] = paths
        hizli.__path__[:] = packages
        sys.dont_write_bytecode = no_cache


def windows(low):
    rgb = np.ascontiguousarray(low[...,::-1])
    for i in range(len(rgb)):
        start = max(0,i-3)
        yield rgb[start:i+4],i-start


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    ops,_ = modules()
    net = load()
    for key in KEYS:
        dest = ROOT/f'{key}.features.npz'
        if dest.exists():
            continue
        low,base,previous,_ = samples(key)
        ids = np.load(OLD/f'{key}.npz')['ids']
        mask = guarded_mask(low,base,previous,confidence(low,net),ids)
        with np.load(GUARD/f'{key}.npz') as saved:
            assert np.array_equal(mask.astype('f2'),saved['mask'])
            assert np.array_equal(protect(base,previous,mask),saved['out'])
        parts = [ops.ozellik(p,i,b) for (p,i),b in zip(windows(low),base,strict=True)]
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez(f,mask=mask,**dict(zip(('x','z','A','G'),map(np.stack,zip(*parts)))))
        dest.with_suffix('.tmp').replace(dest)
        print(key,flush=True)


def completed():
    log = MODEL.parent/'egit.log'
    return MODEL.is_file() and log.is_file() and any(
        line.startswith('bitti ') for line in log.read_text(errors='replace').splitlines())


@torch.no_grad()
def infer(net,base,features):
    ops,_ = modules()
    raw = []
    for i,b in enumerate(base):
        args = ops.tz(*[[features[k][i]] for k in ('x','z','A','G')])
        y = torch.from_numpy(gray(b))[None,None]/255
        _,result = net(*args,y)
        if not torch.isfinite(result).all():
            raise ValueError('non-finite luminance')
        delta = ((result-y)*255)[0,0].numpy()
        raw.append(np.clip(np.rint(b+delta[...,None]),0,255).astype('uint8'))
    return np.stack(raw)


def restore(low,base,*,mask=None):
    """Run the complete frozen mask and final Phase 8 on one uncut BGR sequence."""
    from hizli.v2_object import load as load_previous, restore as previous
    if not completed():
        raise RuntimeError('Final Phase 8 weights unavailable')
    if low.shape!=(12,128,128,3) or base.shape!=(12,384,384,3):
        raise ValueError('Expected 12 aligned 128 and 384 pixel BGR crops')
    if low.dtype!=np.uint8 or base.dtype!=np.uint8:
        raise ValueError('Expected uint8 BGR')
    if mask is None:
        old,_,ids = previous(low,base,load_previous())
        mask = guarded_mask(low,base,old,confidence(low,load()),ids)
    ops,constructor = modules()
    parts = [ops.ozellik(p,i,b) for (p,i),b in zip(windows(low),base,strict=True)]
    inputs = dict(zip(('x','z','A','G'),map(np.stack,zip(*parts))))
    net = constructor()
    net.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True))
    raw = infer(net.eval(),base,inputs)
    return protect(base,raw,mask),mask


if __name__=='__main__':
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    prepare()
