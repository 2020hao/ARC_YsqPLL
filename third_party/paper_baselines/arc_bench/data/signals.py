"""Historical four-model 1 ms guard. Not the upstream 40 ms protocol."""
import hashlib, os
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
ROOT = None

def process(row):
    path=Path(row['source_path']); out=ROOT/'signals_v3'/f"{row['record_id']}.npz"
    if out.exists():raise FileExistsError(out)
    if path.stat().st_size!=row['source_size']:raise ValueError('source size changed')
    with path.open('rb') as f:
        if hashlib.sha256(f.read(56)).hexdigest()!=row['source_header_sha256']:raise ValueError('header changed')
    # Buffered sequential reads avoid thousands of tiny remote mmap page faults.
    signal=np.empty(row['samples'],dtype=np.float64)
    with path.open('rb', buffering=16*1024*1024) as stream:
        stream.seek(56)
        for start in range(0,row['samples'],131072):
            n=min(131072,row['samples']-start)
            block=stream.read(n*8*8)
            if len(block)!=n*8*8:raise ValueError('truncated BIN payload')
            signal[start:start+n]=np.frombuffer(block,dtype='<f8').reshape(n,8)[:,row['channel_index']]
    if not np.isfinite(signal).all():raise ValueError('non-finite waveform')
    result={}
    # Consistently discard flat 20 ms intervals for all models: per-window
    # min-max (ArcNet) and z-score/RPM are undefined for zero-range inputs.
    # A 100 ms wavelet window is excluded if it contains any flat 20 ms unit.
    baseline=resample_poly(signal,1,200,window=('kaiser',5.0))
    n20=len(signal)//40000
    block20=baseline[:n20*200].reshape(n20,200)
    flat20=np.ptp(block20,axis=1)<=1e-12
    result['flat_20ms_start']=np.flatnonzero(flat20).astype(np.int64)*40000
    for name,decimation,raw_window in [('arcnet',200,40000),('base100k',20,40000),('wavelet',80,200000)]:
        signal_down=baseline if name=='arcnet' else resample_poly(signal,1,decimation,window=('kaiser',5.0))
        expected=raw_window//decimation;count=len(signal)//raw_window
        starts=np.arange(count,dtype=np.int64)*raw_window;ends=starts+raw_window
        # A window must lie entirely inside a single labeled region; never bridge boundaries.
        # scipy resample_poly's default FIR has half length 10*decimation;
        # 2000 raw samples is the largest support across these three rates.
        # Reserve that margin around both labels to prevent filtering across them.
        margin=2000
        arc=(starts>=row['onset_sample']+margin)&(ends<=row['end_sample']-margin)
        normal=(ends<=row['onset_sample']-margin)|(starts>=row['end_sample']+margin)
        usable=(~flat20[:count] if raw_window==40000 else ~flat20[:count*5].reshape(count,5).any(axis=1))
        selected=(arc|normal)&usable
        windows=signal_down[:count*expected].reshape(count,expected)[selected].astype(np.float32)
        labels=arc[selected].astype(np.int64)
        if not np.isfinite(windows).all():raise ValueError('invalid resampled data')
        if name=='arcnet':
            lo=windows.min(axis=1,keepdims=True);span=windows.max(axis=1,keepdims=True)-lo
            if (span<=1e-12).any():raise ValueError('constant arcnet input')
            windows=(windows-lo)/span
        result[name+'_x']=windows;result[name+'_y']=labels;result[name+'_start']=starts[selected]
    temp=out.with_suffix('.tmp.npz');np.savez_compressed(temp,**result);os.replace(temp,out)
    return {'record_id':row['record_id'],'flat_20ms_count':int(flat20.sum()),'counts':{k:int(len(result[k+'_y'])) for k in ('arcnet','base100k','wavelet')},
            'class_counts':{k:np.bincount(result[k+'_y'],minlength=2).tolist() for k in ('arcnet','base100k','wavelet')},
            'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
