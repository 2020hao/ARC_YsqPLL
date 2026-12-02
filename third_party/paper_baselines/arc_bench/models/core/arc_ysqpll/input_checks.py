"""Bind the study runner to reviewed self/public data, including history masks."""
from pathlib import Path
import numpy as np
from arc_bench.io import read, rows, sha

def history_mask(root, count):
    path=Path(root)/'mask.npy'
    mask=np.load(path) if path.exists() else np.ones((count,9),dtype=np.float32)
    if mask.shape!=(count,9) or not np.isin(mask,(0,1)).all() or not np.all(mask[:,-1]==1):
        raise ValueError('Invalid native history mask')
    return mask.astype(np.float32,copy=False)

def validate(root):
    root=Path(root); info=read(root/'COMPLETE.json')
    if info.get('dataset')=='zenodo5501527':
        from arc_bench.data.public_core import validate
        return validate(root)
    if info['status']!='complete' or info['channel_index']!=6 or info['label_guard_ms']!=40:
        raise ValueError('Expected reviewed CH6/40 ms inputs')
    for name,digest in info['files'].items():
        if sha(root/name)!=digest: raise ValueError('Input changed: '+name)
    records=rows(root/'record_manifest.jsonl')
    if any(r['target'] in {'微波炉','台灯','电视'} for r in records): raise ValueError('Excluded target')
    x=np.load(root/'inputs.npy',mmap_mode='r'); y=np.load(root/'labels.npy')
    if x.shape!=(len(y),9,5,64): raise ValueError('Core input shape mismatch')
    coverage=np.zeros(len(y),dtype=np.int8); groups=np.load(root/'groups.npy')
    for f in range(4):
        with np.load(root/f'roles_f{f}.npz') as z: tr=z['outer_train'];te=z['test']
        if not np.array_equal(np.sort(np.r_[tr,te]),np.arange(len(y))) or set(groups[tr])&set(groups[te]):
            raise ValueError('Outer partition leakage')
        coverage[te]+=1
    if not np.all(coverage==1): raise ValueError('Incomplete outer-test coverage')
