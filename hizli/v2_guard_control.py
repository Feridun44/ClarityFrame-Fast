"""Faz 8 companion. CPU-only, luminance T,H,W arrays at a common resolution."""
import numpy as np
from hizli.v2_guard import matched, protect
from hizli.v2 import blur


def check(base,candidate,truth,mask):
    if not (base.shape==candidate.shape==truth.shape==mask.shape and base.ndim==3):
        raise ValueError('expected matching T,H,W arrays')
    if not all(a.dtype==np.uint8 for a in (base,candidate,truth)):
        raise ValueError('expected uint8 luminance')
    result = protect(base,candidate,mask)
    control = matched(base,result)
    stats = {}
    for name,x in [('base',base),('candidate',candidate),('matched',control),('guarded',result)]:
        y = x.astype('f')
        err = y-truth
        band = np.stack([f-blur(f,2) for f in y])
        stats[name] = dict(mae=float(np.abs(err).mean()),texture=float(band.std()),
                           outside_changed=float((x[mask==0]!=base[mask==0]).mean())
                           if np.any(mask==0) else None)
    return result,stats
