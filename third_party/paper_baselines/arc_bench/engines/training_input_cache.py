"""Execution-only caches: identical samples, dtypes, ordering and learned state.

ARC_INPUT_PIPELINE=baseline preserves historical per-batch input delivery.
No model, optimizer, precision, seed or partition is changed here.
"""
import hashlib
import os
import time
from pathlib import Path
import numpy as np

class FenetTrainingCache:
    def __init__(self, torch, source, ids, labels, *, reserve_bytes=8*1024**3):
        if source.dtype != np.float32 or source.shape[1:] != (3,100,100):
            raise ValueError('Expected unchanged float32 ArcFENet images')
        ids=np.asarray(ids,dtype=np.int64)
        if ids.ndim!=1 or len(np.unique(ids))!=len(ids):raise ValueError('Unique training indices required')
        needed=len(ids)*(int(np.prod(source.shape[1:]))*source.dtype.itemsize+8)
        free,_=torch.cuda.mem_get_info()
        self.x=self.y=None
        self.receipt=dict(mode='gpu_training_cache',training_rows=len(ids),bytes=needed,
                          fit_indices_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                          reserve_bytes=reserve_bytes,free_before_bytes=free)
        if needed>free-reserve_bytes:
            self.receipt.update(mode='baseline',reason='insufficient_cache_headroom',setup_seconds=0.)
            return
        start=time.perf_counter()
        self.x=torch.empty((len(ids),*source.shape[1:]),dtype=torch.float32,device='cuda')
        self.y=torch.as_tensor(np.asarray(labels[ids]),dtype=torch.int64,device='cuda')
        for start_row in range(0,len(ids),1024):
            block=np.ascontiguousarray(source[ids[start_row:start_row+1024]])
            self.x[start_row:start_row+len(block)].copy_(torch.from_numpy(block))
        torch.cuda.synchronize()
        self.receipt['setup_seconds']=time.perf_counter()-start
        self.torch=torch

    @property
    def active(self):return self.x is not None

    def batch(self, positions):
        ix=self.torch.as_tensor(np.asarray(positions),dtype=self.torch.int64,device='cuda')
        return self.x[ix],self.y[ix]

def make_fenet_cache(torch,data,ids,labels):
    mode=os.environ.get('ARC_INPUT_PIPELINE','optimized')
    if mode not in ('baseline','optimized'):raise ValueError('Unknown ARC_INPUT_PIPELINE mode')
    if mode=='baseline':return None
    source=np.load(Path(data)/'features/x.npy',mmap_mode='r',allow_pickle=False)
    cache=FenetTrainingCache(torch,source,ids,labels)
    return cache

