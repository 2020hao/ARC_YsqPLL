import json
from pathlib import Path
import numpy as np
from arc_bench.io import sha
ROOT=None

def read_checked(method,part):
    data=ROOT/(method+'_data');meta=json.loads((data/f'{part}_summary.json').read_text(encoding='utf8'))
    xp=data/f'{part}_x.npy';yp=data/f'{part}_y.npy';mp=data/f'{part}.jsonl'
    for path,k in ((xp,'x_sha256'),(yp,'y_sha256'),(mp,'manifest_sha256')):
        if sha(path)!=meta[k]:raise ValueError('preprocessed file hash mismatch')
    source={r['record_id']:r for r in (json.loads(s) for s in (ROOT/'input_manifest.jsonl').read_text(encoding='utf8').splitlines())}
    rows=[json.loads(s) for s in mp.read_text(encoding='utf8').splitlines()]
    x=np.load(xp,mmap_mode='r');y=np.load(yp)
    if len(x)!=len(y) or len(rows)!=len(y):raise ValueError('dataset size mismatch')
    seen=set();variants={};w=200000 if method=='wavelet' else 40000
    for row,label in zip(rows,y):
        r=source[row['record_id']]; start=row['start_sample'];stop=start+w
        margin=2000
        expected=1 if start>=r['onset_sample']+margin and stop<=r['end_sample']-margin else 0 if stop<=r['onset_sample']-margin or start>=r['end_sample']+margin else None
        if row['split']!=part or r['split']!=part or int(label)!=expected or row['label']!=expected:raise ValueError('invalid split or crossing label')
        if any(row[k]!=r[k] for k in ('target','folder','background_combo_id')):raise ValueError('source identity mismatch')
        key=(row['record_id'],start,row['variant'])
        if key in seen:raise ValueError('duplicate window')
        seen.add(key)
        variants.setdefault((row['record_id'],start),set()).add(row['variant'])
    required=set(range(20)) if method=='wavelet' and part=='train' else {0}
    if any(v!=required for v in variants.values()):raise ValueError('incomplete or unexpected augmentation variants')
    return x,y,meta
