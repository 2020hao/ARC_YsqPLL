"""Current unweighted affine fit and fixed whole-path gate; no head selection."""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from . import fitting
from .fusion import corrected_margin

def calibration(z,y):
    """Exact objective and bounds from hzy current_correction_20261109/heads.py."""
    def fun(v):
        a=np.exp(v[0]);b=v[1];s=a*z+b;err=expit(s)-y
        return np.mean(np.logaddexp(0,s)-y*s),np.array([np.mean(err*a*z),err.mean()])
    r=minimize(fun,[0.,0.],jac=True,method='L-BFGS-B',bounds=[(-5,5),(-20,20)])
    if not r.success:raise RuntimeError(r.message)
    return dict(slope=float(np.exp(r.x[0])),intercept=float(r.x[1]),objective=float(r.fun),
                fit_n=len(y),method='hzy_current_unweighted_BCE_no_L2')

def fit(x,y,raw):
    from arc_bench.runtime import torch_gpu
    torch_gpu()
    x=np.asarray(x);y=np.asarray(y);raw=np.asarray(raw)
    if x.shape!=(len(y),36) or raw.shape!=(len(y),):raise ValueError('Wrong training feature/OOF support')
    if not np.isfinite(x).all() or not np.isfinite(raw).all():raise ValueError('Nonfinite training inputs')
    start=time.perf_counter();cal=calibration(raw,y);cal_seconds=time.perf_counter()-start
    offset=cal['slope']*raw+cal['intercept'];indices=np.arange(len(y))
    start=time.perf_counter()
    _,distance,state=fitting.fit(x,y,offset,indices,np.arange(36),1,device='cuda',epochs=80)
    threshold=max(float(np.quantile(distance[indices[y[indices]==0]],.95)),1e-6)
    state.update(calibration_slope=cal['slope'],calibration_intercept=cal['intercept'],
                 gate_threshold=threshold,fusion='whole_path',strength=1.)
    return cal,state,dict(calibration_only_seconds=cal_seconds,dual_extra_seconds=time.perf_counter()-start)

def predict(raw,x,cal,state):
    return dict(calibration_only=cal['slope']*raw+cal['intercept'],dual_rcr=corrected_margin(state,raw,x))
