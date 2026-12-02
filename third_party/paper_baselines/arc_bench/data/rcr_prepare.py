"""Extract seven start-aligned variants from native CH6 BIN on the data server.

Original anchors, labels and folds are inherited verbatim. Shift selection is
label blind; validity/constant-window checks occur afterwards. No model fitting.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.signal import firwin, kaiserord, upfirdn, resample_poly
from .rcr_start import RCRStartClock, label_for_support
from .repository_inputs import read_current
from .prepare import check_membership
from ..io import read, rows, sha, write, write_rows

SPECS = {'arcnet':('old20',200,40000,2000),
         'arc1':('old20',20,40000,2000), 'rwham':('old20',20,40000,2000),
         'wavelet':('wavelet',80,200000,2000),
         'fenet':('repo20',8,40000,80000),
         'hydra':('repo20',40,40000,80000), 'fusion':('repo20',40,40000,80000)}


def streams(raw):
    result = {str(d):resample_poly(raw,1,d,window=('kaiser',5.0)) for d in (200,20,80)}
    count,beta=kaiserord(80,.1);count+=1-count%2
    current=upfirdn(firwin(count,450000,fs=2000000,window=('kaiser',beta)),raw,down=2)[:(len(raw)+1)//2]
    h50=firwin(401,20000,fs=1000000,window=('kaiser',7.5))
    result['fenet']=upfirdn(firwin(401,112500,fs=1000000,window=('kaiser',7.5)),current,down=4)[:(len(current)+3)//4]
    result['signed']=upfirdn(h50,current,down=20)[:(len(current)+19)//20]
    result['hydra']=upfirdn(h50,np.abs(current),down=20)[:(len(current)+19)//20]
    return result


def waveform(model, start, signals):
    _,d,duration,_=SPECS[model]
    key={'arcnet':'200','arc1':'20','rwham':'20','wavelet':'80','fusion':'signed'}.get(model,model)
    x=signals[key][start//d:start//d+duration//d].astype(np.float32)
    if len(x)!=duration//d or not np.isfinite(x).all():raise ValueError('Invalid crop')
    if model=='arcnet':
        span=np.ptp(x)
        if span<=1e-12:raise ValueError('Constant ArcNet crop')
        x=(x-x.min())/span
    return x


def process(job):
    record, parents, bin_root, output=job
    out=Path(output)/'records'/record['record_id'];out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();raw=read_current(record,bin_root)
    raw_hash=hashlib.sha256(raw.tobytes()).hexdigest()
    clock=RCRStartClock();selector=clock.consume(raw);signals=streams(raw)
    arrays={};report={};all_rows={};rejects=[]
    # Save exact old-grid crops to compare with the old cached arrays on 205.
    for model,(kind,decimation,duration,guard) in SPECS.items():
        original=parents[kind];kept=[];waves=[];counts=Counter();probes=[];probe_ids=[]
        for number,w in enumerate(original):
            nominal=int(w['start_sample'])
            if number<2:
                probes.append(waveform(model,nominal,signals));probe_ids.append(w['_original_index'])
            selection=selector.select(nominal,duration,decimation)
            start=selection['start_sample'];expected=label_for_support(record,start,duration,guard)
            if expected!=w['label']:
                reason='shifted_label_support_invalid'
            else:
                # Retain the historical flat-window rule; 10 kHz inspection grid.
                flat=signals['200'][start//200:start//200+duration//200]
                reason='constant_window' if len(flat)!=duration//200 or np.any(np.ptp(flat.reshape(-1,200),axis=1)<=1e-12) else None
            if reason:
                counts[reason]+=1;rejects.append(dict(model=model,original_index=w['_original_index'],reason=reason,**selection));continue
            x=waveform(model,start,signals)
            item={**w,**selection,'original_index':w['_original_index'],
                  'original_start_sample':nominal,'label_guard_samples':guard,'duration_samples':duration}
            item.pop('_original_index',None);kept.append(item);waves.append(x)
            counts[selection['alignment']]+=1
            if selection['fallback_reason']:counts['fallback:'+selection['fallback_reason']]+=1
        arr=np.asarray(waves,dtype=np.float32).reshape(-1,duration//decimation)
        arrays[model]=arr
        arrays[model+'_probe']=np.asarray(probes,dtype=np.float32).reshape(-1,duration//decimation)
        arrays[model+'_probe_ids']=np.asarray(probe_ids,dtype=np.int64)
        all_rows[model]=kept
        report[model]=dict(parent_windows=len(original),kept=len(kept),counts=dict(counts))
    np.savez_compressed(out/'waves.npz',**arrays)
    # Compact immutable phase trace, sufficient to replay boundary selection.
    fields=['available_sample','estimate_time_s','phase_rad','phase_usable','reference_segment','reference_epoch']
    np.savez_compressed(out/'clock.npz',**{k:np.asarray([r[k] for r in clock.rows]) for k in fields})
    write(out/'windows.json',all_rows);write_rows(out/'rejected.jsonl',rejects)
    write(out/'COMPLETE.json',dict(record_id=record['record_id'],seconds=time.perf_counter()-started,
        source_channel_sha256=raw_hash,models=report,files={n:sha(out/n) for n in ['waves.npz','clock.npz','windows.json','rejected.jsonl']}))
    return read(out/'COMPLETE.json')


def prepare(root,bin_root,workers):
    root=Path(root);records=rows(root/'parents/old20/record_manifest.jsonl')
    check_membership(records,allow_background_overlap=True)
    if len(records)!=450:raise ValueError('Expected original 450 permitted recordings')
    by_kind={};bindings={}
    for kind in ['old20','repo20','wavelet']:
        path=root/'parents'/kind;ws=rows(path/'windows.jsonl');by_record=defaultdict(list)
        y=np.load(path/'labels.npy')
        if len(ws)!=len(y):raise ValueError('Parent labels differ')
        for i,w in enumerate(ws):
            if w['label']!=int(y[i]):raise ValueError('Parent label ordering differs')
            by_record[w['record_id']].append({**w,'_original_index':i})
        by_kind[kind]=by_record;bindings[kind]={p.name:sha(p) for p in path.iterdir() if p.is_file()}
    write(root/'PREPARATION_PROTOCOL.json',dict(records=450,specs=SPECS,parent_files=bindings,
        label_blind=True,decision='original nominal right edge',selection='latest observed same-segment phase crossing at or before original start',
        no_phase_warp=True,original_filters_unchanged=True,old_resample_poly_acausal=True,
        flat_rule='original 10 kHz range check; start floored to its sample grid',workers=workers))
    (root/'records').mkdir(exist_ok=True)
    jobs=[(r,{k:by_kind[k][r['record_id']] for k in by_kind},str(bin_root),str(root)) for r in records]
    receipts=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(process,j):j[0]['record_id'] for j in jobs}
        for f in as_completed(futures):
            receipts.append(f.result());write(root/'progress.json',dict(completed=len(receipts),total=450,last=receipts[-1]['record_id']))
            print('RECORD',len(receipts),'/450',receipts[-1]['record_id'],flush=True)
    write(root/'PREPARED.json',dict(status='complete',records=450,receipts=receipts,protocol_sha256=sha(root/'PREPARATION_PROTOCOL.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--bin-root',required=True,type=Path);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    try:prepare(a.root,a.bin_root,a.workers)
    except Exception as e:
        write(a.root/'FAILED.json',dict(error=str(e),traceback=traceback.format_exc()));raise
