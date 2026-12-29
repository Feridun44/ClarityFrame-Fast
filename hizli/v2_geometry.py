"""Subpixel registration and robust multi-frame reconstruction.

Observation model: Y_i = D B W_i X + N_i. Positions are LR pixels, flow maps the
center frame onto frame i. Compression is not modelled, it only enters as noise.
"""
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F


def gray(frame):
    return frame.astype('f') if frame.ndim == 2 else cv.cvtColor(frame, cv.COLOR_RGB2GRAY).astype('f')


def register(center, other, method='ecc'):
    """2x3 matrix taking center coordinates to coordinates in other, or None."""
    a, b = gray(center), gray(other)
    eye = np.eye(2, 3, dtype='f')
    if method == 'phase':
        window = cv.createHanningWindow(a.shape[::-1], cv.CV_32F)
        (dx, dy), _ = cv.phaseCorrelate(a, b, window)
        eye[:, 2] = dx, dy
        return eye
    if method == 'lk':
        p = cv.goodFeaturesToTrack(a.astype('uint8'), 600, .01, 5)
        if p is None or len(p) < 8:
            return None
        q, ok, _ = cv.calcOpticalFlowPyrLK(a.astype('uint8'), b.astype('uint8'), p, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() == 1
        if ok.sum() < 8:
            return None
        return cv.estimateAffinePartial2D(p[ok], q[ok], method=cv.RANSAC, ransacReprojThreshold=.5)[0]
    if method == 'ecc':
        start = register(center, other, 'lk')
        start = eye if start is None else start.astype('f')
        try:
            return cv.findTransformECC(a, b, start, cv.MOTION_AFFINE, (3, 60, 1e-6), None, 5)[1]
        except cv.error:
            return None
    raise ValueError(method)


def dense(matrix, shape):
    matrix = np.asarray(matrix,dtype=np.float32)
    y, x = np.indices(shape, dtype="f")
    return np.stack([matrix[0, 0]*x+matrix[0, 1]*y+matrix[0, 2]-x,
                     matrix[1, 0]*x+matrix[1, 1]*y+matrix[1, 2]-y], -1)


def reconstruct(start, observed, flows, trust=None, scale=3, steps=40, prior=.02, tolerance=0., rate=1., device='cpu',
                sampling='bicubic'):
    """Refine luma `start` (H*scale, W*scale) so that it explains every observation.

    observed: n LR luma frames. flows: n backward flows, from the pixels of frame i
    to the center frame. trust: n maps in [0, 1] on the grid of frame i.
    The update is a robust iterative back projection with the exact adjoint, and
    `prior` keeps pixels without evidence at their starting value. Residuals up to
    `tolerance` gray levels are treated as compression error and are ignored.
    """
    y = torch.from_numpy(np.stack(observed).astype('f')).to(device)[:, None]
    n, _, h, w = y.shape
    flow = torch.from_numpy(np.stack(flows).astype('f')).to(device).permute(0, 3, 1, 2)
    flow = F.interpolate(flow, scale_factor=scale, mode='bilinear', align_corners=False)
    gy, gx = torch.meshgrid(torch.arange(h*scale, device=device), torch.arange(w*scale, device=device), indexing='ij')
    px, py = gx+flow[:, 0]*scale, gy+flow[:, 1]*scale
    grid = torch.stack([(2*px+1)/(w*scale)-1, (2*py+1)/(h*scale)-1], -1)
    inside = ((grid.abs() < 1).all(-1)).float()[:, None]
    c = F.avg_pool2d(inside, scale).floor()
    if trust is not None:
        c = c*torch.from_numpy(np.stack(trust).astype('f')).to(device)[:, None]
    base = torch.from_numpy(start.astype('f')).to(device)[None, None]
    x = base.clone().requires_grad_(True)
    total = c.sum().clamp(min=1)/(h*w)
    velocity = torch.zeros_like(base)
    for _ in range(steps):
        warped = F.grid_sample(x.expand(n, -1, -1, -1), grid, mode=sampling, padding_mode='border', align_corners=False)
        r = F.avg_pool2d(warped, scale)-y
        r = F.relu(r-tolerance)-F.relu(-r-tolerance)
        loss = (c*(r*r+4).sqrt()).sum()/total + prior*(x-base).square().sum()/scale**2
        g, = torch.autograd.grad(loss, x)
        velocity = .8*velocity+g
        x = (x-rate*scale**2*velocity).detach().requires_grad_(True)
    return x.detach().clamp(0, 255)[0, 0].cpu().numpy()
