"""Audited Wiener preprocessing; fit_state uses training normal windows only."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
WINDOW = 2000

def wiener(windows, noise_power, alpha=20., beta=2.):
    if noise_power.shape!=(WINDOW//2+1,) or np.any(noise_power<0): raise ValueError('bad noise estimate')
    y=np.fft.rfft(windows,axis=-1)
    observed=np.square(np.abs(y))
    signal=np.maximum(observed-noise_power,0.0)
    denominator=signal+alpha*noise_power
    gain=np.divide(signal,denominator,out=np.ones_like(signal),where=denominator>1e-30)**beta
    out=np.fft.irfft(y*gain,n=WINDOW,axis=-1).astype(np.float32)
    if not np.isfinite(out).all(): raise ValueError('nonfinite Wiener output')
    return out
