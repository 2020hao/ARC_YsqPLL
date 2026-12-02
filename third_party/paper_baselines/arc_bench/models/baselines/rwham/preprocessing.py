"""Relative-position matrix, Eq. 9, and lower-origin rendering."""
import numpy as np
PAPER_ROW_ORIGIN = "lower"

def rpm(signal, p=20):
    s=np.asarray(signal,dtype=np.float64)
    if s.shape!=(2000,) or not np.isfinite(s).all():raise ValueError('invalid one-cycle signal')
    std=s.std()
    if std<=1e-12:raise ValueError('zero-variance input')
    t=(s-s.mean())/std
    d=np.array([np.mean(t[i:i+p]) for i in range(0,len(t),p)]) if len(t)%p else t.reshape(-1,p).mean(axis=1)
    # Equation (9): Q[row i, column j] = d[j] - d[i].
    q=d[None,:]-d[:,None];span=q.max()-q.min()
    if span<=1e-12:raise ValueError('constant PAA sequence')
    return np.floor((q-q.min())/span*255+0.5).clip(0,255).astype(np.uint8)


def rgb(batch, lut, *, row_origin='upper'):
    from torch import nn
    # Cached RPMs store Eq. (9) in mathematical order. Orient only the rendered image.
    if row_origin == 'lower':
        batch = batch.flip(-2)
    elif row_origin != 'upper':
        raise ValueError(f'Unknown RPM image row origin: {row_origin!r}')
    x=lut[batch.long()].permute(0,3,1,2)
    return nn.functional.interpolate(x,size=(244,244),mode='bilinear',align_corners=False)
