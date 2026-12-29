"""How much a set of shifted LR samples can tell about detail above the LR grid.

At scale s, s*s frequencies f+k of the sharp image fold onto one LR frequency f. A frame
displaced by d observes their sum with phases exp(2 pi i k.d). The detail can be
separated only if the phases of the frames differ, so the measure is a property of the
set. The center frame is always the sample at (0, 0).

The sharp image has a 1/|f|^2 power spectrum and every LR pixel averages its own area.
Both are assumptions about natural images, not values fitted to a test.
"""
import cv2 as cv
import numpy as np


def _spectrum(scale, axes):
    """Folded frequencies of every sampled f: integer orders, prior power, amplitude.

    f+k runs over the band the fine grid can hold, -scale/2 to scale/2. For an even
    scale the orders therefore depend on the sign of f.
    """
    side = np.arange(scale)
    f = (np.arange(4)+.5)/4-.5
    if axes == 1:
        k, f = side[:, None], f[f > 0, None]
    else:
        k = np.array([(x, y) for y in side for x in side])
        f = np.array([(x, y) for y in f for x in f if x > 0])
    v = (f[:, None]+k+scale/2) % scale-scale/2
    power = 1/np.square(v).sum(-1)
    return np.rint(v-f[:, None]).astype('f'), power, power**.5*np.sinc(v).prod(-1)


def _gain(phase, trust, scale, snr, sigma=None, mean=False):
    """Explained part of the variance the center frame leaves open."""
    k, power, amplitude = _spectrum(scale, phase.shape[-1])
    n = power.shape[1]
    eye, top, bottom, last = np.eye(n, dtype='f'), 0, 0, None
    for order, p, h in zip(k, power, amplitude):
        if last is None or not np.array_equal(order, last):
            a, last = np.exp(2j*np.pi*(phase@order.T)).astype('complex64'), order
            if sigma is None:
                gram = np.einsum('nhw,nhwi,nhwj->hwij', trust, a.conj(), a)
        if sigma is not None:
            # Jitter scales every frequency by e, the lost power acts as extra noise.
            e = np.exp(-2*np.pi**2*sigma[..., None]**2/p)
            t = trust/(1+snr*(h*h*(1-e*e)).sum(-1))
            gram = np.einsum('nhw,nhwi,nhwj->hwij', t, a.conj()*e, a*e)
        total = gram+1
        if mean:
            total = total/(1+trust.sum(0)[..., None, None])

        def left(g):
            m = np.linalg.inv((eye+snr*h[:, None]*g*h).astype('complex64'))
            return (np.einsum('...kk->...k', m).real*p).sum(-1)
        alone = left(np.ones_like(eye))
        top, bottom = top+alone-left(total), bottom+alone
    return np.clip(top/bottom, 0, 1).astype('f')


def information(offsets, weights, sigma=None, scale=3, snr=1., step=1, only=None):
    """Maps in 0..1 on the LR grid.

    offsets: (n, H, W, 2) x, y displacements in LR pixels, without the center frame.
    weights: (n, H, W) alignment trust. sigma: expected registration error in pixels.
    snr: signal to noise power at one cycle per LR pixel. The default 1 ranked measured
    reconstruction gains best, see docs/v3-kanit.md. step: evaluate every step-th
    pixel and interpolate.
    diversity is the noise-free geometry of the visible samples, repeats add nothing.
    alignment is their mean trust. only: names of the maps to compute.
    recoverable counts trust, registration error and the
    noise reduction by repeats. axis_x and axis_y are the diversity along one axis.
    """
    offsets, weights = np.asarray(offsets, 'f'), np.asarray(weights, 'f')
    if offsets.shape != (*weights.shape, 2):
        raise ValueError('offsets (n,H,W,2) and weights (n,H,W) required')
    shape = weights.shape[1:]
    names = only or ('diversity', 'alignment', 'recoverable', 'axis_x', 'axis_y')
    if not len(weights):
        return {k: np.zeros(shape, 'f') for k in names}
    at = np.s_[:, step//2::step, step//2::step] if min(shape) > step else np.s_[:]
    f, w = offsets[at], np.clip(weights[at], 0, 1)
    visible = (w > .02).astype('f')
    s = None if sigma is None else np.broadcast_to(np.asarray(sigma, 'f'), weights.shape)[at]
    kinds = {
        'diversity': lambda: _gain(f, visible, scale, 1e3, mean=True),
        'alignment': lambda: (w*visible).sum(0)/np.maximum(visible.sum(0), 1),
        'recoverable': lambda: _gain(f, w, scale, snr, s),
        'axis_x': lambda: _gain(f[..., :1], visible, scale, 1e3, mean=True),
        'axis_y': lambda: _gain(f[..., 1:], visible, scale, 1e3, mean=True)}
    maps = [kinds[n]() for n in names]
    return {n: cv.resize(m, shape[::-1], interpolation=cv.INTER_LINEAR) if m.shape != shape else m.astype('f')
            for n, m in zip(names, maps)}
