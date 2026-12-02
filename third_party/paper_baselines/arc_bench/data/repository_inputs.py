"""BIN -> local core and three-baseline inputs on one reviewed common cohort.

Preprocessing only. Reuses the supplied four-fold membership and 20 ms parent
IDs. No random split, label fitting, RF selection or HYDRA scaler is run here.
"""
from collections import defaultdict
import hashlib
import struct
from pathlib import Path
import numpy as np
from scipy.signal import firwin, kaiserord, upfirdn, resample_poly
from ..io import rows, read, write, write_rows, sha
from .prepare import check_membership

def read_current(row, bin_root=None):
    path = Path(row['source_path'])
    if bin_root is not None:
        relative = row['source_path'].replace('\\','/').split('/人工对齐_BIN/',1)[1]
        path = (Path(bin_root)/relative).resolve()
        if not path.is_relative_to(Path(bin_root).resolve()): raise ValueError('BIN path escapes root')
    if path.stat().st_size != row['source_size']: raise ValueError('BIN size changed')
    with path.open('rb') as f: header = f.read(56)
    device, timestamp, channels, fs, n = struct.unpack('<32sQIIQ', header)
    if (hashlib.sha256(header).hexdigest() != row['source_header_sha256']
            or channels != 8 or fs != 2_000_000 or n != row['samples'] or row['channel_index'] != 6
            or path.stat().st_size != 56+n*channels*8): raise ValueError('BIN header/channel mismatch')
    raw = np.memmap(path,dtype='<f8',offset=56,shape=(n,8))[:,6].copy()
    if not np.isfinite(raw).all(): raise ValueError('Nonfinite CH6 current')
    return raw

def baseline_signals(raw, starts):
    # Same causal FIR designs and per-window Fusion construction as the audited adapter.
    count,beta = kaiserord(80,(500000-400000)/1000000); count += 1-count%2
    h = firwin(count,450000,fs=2000000,window=('kaiser',beta))
    current = upfirdn(h,raw,down=2)[:(len(raw)+1)//2]
    h250 = firwin(401,112500,fs=1000000,window=('kaiser',7.5))
    h50 = firwin(401,20000,fs=1000000,window=('kaiser',7.5))
    native = upfirdn(h250,current,down=4)[:(len(current)+3)//4]
    signed = upfirdn(h50,current,down=20)[:(len(current)+19)//20]
    rectified = upfirdn(h50,np.abs(current),down=20)[:(len(current)+19)//20]
    fenet = np.asarray([native[int(s)//8:int(s)//8+5000] for s in starts],dtype=np.float32)
    waves = np.asarray([signed[int(s)//40:int(s)//40+1000] for s in starts],dtype=np.float32)
    hydra = np.asarray([rectified[int(s)//40:int(s)//40+1000] for s in starts],dtype=np.float32)
    low = resample_poly(waves,1,4,axis=-1).astype(np.float32)
    temporal = np.stack([low,np.gradient(low,axis=-1),np.gradient(np.gradient(low,axis=-1),axis=-1)],axis=1)[:,None]
    spectrum = np.abs(np.fft.rfft(low,axis=-1))[:,1:].astype(np.float32)
    return {'fenet_250k':fenet,'hydra_50k':hydra,'fusion_temporal':temporal,'fusion_spectrum':spectrum}

def prepare(parent, output, bin_root=None, allow_shared_backgrounds=False):
    from ..models.core.arc_ysqpll.prepare import from_record
    from ..models.core.arc_ysqpll._source_dynamic_state_net_summary import native_dynamic_summary
    import torch
    parent=Path(parent); output=Path(output)
    if output.exists(): raise FileExistsError('Use a new output directory')
    binding=read(parent/'data_binding.json')['files']
    names=['record_manifest.jsonl','windows.jsonl','labels.npy']+[f'roles_f{f}.npz' for f in range(4)]
    for name in names:
        if sha(parent/name)!=binding[name]: raise ValueError('Parent changed: '+name)
    records=rows(parent/'record_manifest.jsonl'); windows=rows(parent/'windows.jsonl'); labels=np.load(parent/'labels.npy')
    check_membership(records,allow_background_overlap=allow_shared_backgrounds)
    jobs=defaultdict(list)
    for i,w in enumerate(windows):
        if w['global_index']!=i or w['label']!=int(labels[i]): raise ValueError('Parent window identity mismatch')
        jobs[w['record_id']].append(w)
    output.mkdir(parents=True); cache=output/'record_inputs'; cache.mkdir()
    selected=[]; receipts=[]
    for row in records:
        raw=read_current(row,bin_root); x,ws,supports=from_record(raw,row,jobs[row['record_id']])
        features=baseline_signals(raw,[w['start_sample'] for w in ws])
        path=cache/(row['record_id']+'.npz'); np.savez(path,inputs=x,supports=supports,**features)
        receipts.append({'record_id':row['record_id'],'file':path.name,'sha256':sha(path),
                         'source_channel_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'windows':len(ws)})
        selected.extend(ws)
    core=output/'core'; baseline=output/'baselines'; meta=baseline/'metadata'
    core.mkdir(); meta.mkdir(parents=True)
    n=len(selected); shapes={'inputs':(n,9,5,64),'fenet_250k':(n,5000),'hydra_50k':(n,1000),
                             'fusion_temporal':(n,1,3,250),'fusion_spectrum':(n,125)}
    maps={k:np.lib.format.open_memmap((core if k=='inputs' else baseline)/(k+'.npy'),mode='w+',dtype=np.float32,shape=v) for k,v in shapes.items()}
    pos=0
    for receipt in receipts:
        with np.load(cache/receipt['file']) as z:
            end=pos+receipt['windows']
            for k,dest in maps.items(): dest[pos:end]=z[k]
            pos=end
    for array in maps.values(): array.flush()
    keep=np.asarray([w['global_index'] for w in selected],dtype=np.int64)
    if len(np.unique(keep))!=n: raise ValueError('Repeated selected parent IDs')
    y=labels[keep]; groups=np.asarray([w['condition_key'] for w in selected])
    for folder in [core,meta]:
        np.save(folder/'labels.npy',y); write_rows(folder/'record_manifest.jsonl',records)
        write_rows(folder/'windows.jsonl',[{**w,'parent_global_index':int(k),'global_index':i} for i,(k,w) in enumerate(zip(keep,selected))])
    np.save(core/'keep.npy',keep); np.save(core/'groups.npy',groups); np.save(meta/'parent_global_indices.npy',keep)
    coverage=np.zeros(n,dtype=np.int8)
    for f in range(4):
        with np.load(parent/f'roles_f{f}.npz') as z:
            tr=np.flatnonzero(np.isin(keep,z['outer_train'])); te=np.flatnonzero(np.isin(keep,z['test']))
        if len(tr)+len(te)!=n or not len(tr) or not len(te) or set(groups[tr])&set(groups[te]): raise ValueError('Invalid inherited partition')
        coverage[te]+=1
        for folder in [core,meta]: np.savez(folder/f'roles_f{f}.npz',outer_train=tr,test=te)
    if not np.all(coverage==1): raise ValueError('Every retained window must be tested exactly once')
    summary=np.lib.format.open_memmap(core/'summary.npy',mode='w+',dtype=np.float32,shape=(n,36))
    for start in range(0,n,1024):
        x=torch.from_numpy(np.array(maps['inputs'][start:start+1024],copy=True))
        with torch.inference_mode(): summary[start:start+len(x)]=native_dynamic_summary(x,torch.ones((len(x),9))).numpy()
    summary.flush(); del summary,maps
    meta_names=['record_manifest.jsonl','windows.jsonl','labels.npy','parent_global_indices.npy']+[f'roles_f{i}.npz' for i in range(4)]
    write(meta/'data_binding.json',{'files':{k:sha(meta/k) for k in meta_names}})
    common={'status':'complete','channel_index':6,'label_guard_ms':40,'records':len(records),'windows':n,
            'parent_global_indices':'original frozen fourfold IDs','background_overlap_explicitly_allowed':allow_shared_backgrounds}
    core_names=['inputs.npy','labels.npy','groups.npy','summary.npy','keep.npy','record_manifest.jsonl','windows.jsonl']+[f'roles_f{i}.npz' for i in range(4)]
    write(core/'COMPLETE.json',{**common,'files':{k:sha(core/k) for k in core_names}})
    write(baseline/'COMPLETE.json',{**common,'parent_binding_sha256':sha(meta/'data_binding.json'),
          'files':{k+'.npy':sha(baseline/(k+'.npy')) for k in shapes if k!='inputs'}})
    write(output/'PREPARED.json',{**common,'record_receipts':receipts,'source_parent_sha256':sha(parent/'data_binding.json')})
