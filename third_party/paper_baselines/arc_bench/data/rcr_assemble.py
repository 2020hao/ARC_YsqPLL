"""Verify extraction, zero-shift parity and frozen membership before training."""
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from ..io import read, rows, sha, write, write_rows
from .prepare import check_membership
from .rcr_start import label_for_support
from .rcr_prepare import SPECS


def metadata(parent):
    parent=Path(parent)
    for name,h in read(parent/'data_binding.json')['files'].items():
        if sha(parent/name)!=h:raise ValueError('RCR data hash mismatch '+name)
    records=rows(parent/'record_manifest.jsonl');windows=rows(parent/'windows.jsonl');y=np.load(parent/'labels.npy')
    check_membership(records,allow_background_overlap=True)
    if len(records)!=450 or len(y)!=len(windows):raise ValueError('RCR cohort size')
    source={r['record_id']:r for r in records};groups=np.asarray([w['condition_key'] for w in windows]);assign=[]
    seen=set()
    for i,w in enumerate(windows):
        r=source[w['record_id']];identity=(w['record_id'],w['original_index'])
        if identity in seen:raise ValueError('Duplicate parent identity')
        seen.add(identity)
        if w['global_index']!=i or w['label']!=int(y[i]) or w['outer_test_fold']!=r['outer_test_fold']:raise ValueError('Order/label/fold changed')
        if label_for_support(r,w['start_sample'],w['duration_samples'],w['label_guard_samples'])!=int(y[i]):raise ValueError('Shifted label invalid')
        if w['stop_sample_exclusive']>w['decision_sample'] or w['start_sample']%w['decimation']:raise ValueError('Causality/sample grid')
        if w['start_sample']+w['duration_samples']!=w['stop_sample_exclusive']:raise ValueError('Length changed')
        assign.append(w['outer_test_fold'])
    assign=np.asarray(assign);roles=[];audits=[];coverage=np.zeros(len(y),dtype=int)
    for f in range(4):
        with np.load(parent/f'roles_f{f}.npz') as z:role={k:z[k].copy() for k in z.files}
        tr,te=role['outer_train'],role['test']
        np.testing.assert_array_equal(tr,np.flatnonzero(assign!=f));np.testing.assert_array_equal(te,np.flatnonzero(assign==f))
        if set(groups[tr])&set(groups[te]):raise ValueError('Condition leakage')
        for ix in [tr,te]:
            for g in np.unique(groups[ix]):
                if set(np.unique(y[ix[groups[ix]==g]]))!={0,1}:raise ValueError('Condition lost class '+g)
        coverage[te]+=1;roles.append(role);audits.append(dict(train_windows=len(tr),test_windows=len(te),recording_and_condition_isolation=True,excluded_targets_absent=True))
    if not np.all(coverage==1):raise ValueError('Invalid OOF coverage')
    return records,windows,y,roles,audits


def fusion(waves):
    low=resample_poly(waves,1,4,axis=-1).astype(np.float32)
    temporal=np.stack([low,np.gradient(low,axis=-1),np.gradient(np.gradient(low,axis=-1),axis=-1)],axis=1)[:,None]
    spectrum=np.abs(np.fft.rfft(low,axis=-1))[:,1:].astype(np.float32)
    return temporal,spectrum


def assemble(root, old20, arcnet_parent, repo_data, original_signals):
    root=Path(root);extracted=root/'extracted';prepared=read(extracted/'PREPARED.json')
    records=rows(extracted/'parents/old20/record_manifest.jsonl')
    old20=Path(old20);repo_data=Path(repo_data);original_signals=Path(original_signals)
    original={'arcnet':np.load(Path(arcnet_parent)/'inputs.npy',mmap_mode='r'),
              'arc1':np.load(old20/'raw_100khz.npy',mmap_mode='r'),
              'fenet':np.load(repo_data/'fenet_250k.npy',mmap_mode='r'),
              'hydra':np.load(repo_data/'hydra_50k.npy',mmap_mode='r'),
              'fusion':np.load(repo_data/'fusion_temporal.npy',mmap_mode='r')}
    original['rwham']=original['arc1']
    original_spectrum=np.load(repo_data/'fusion_spectrum.npy',mmap_mode='r')
    old_wavelets=rows(extracted/'parents/wavelet/windows.jsonl')
    allitems={m:[] for m in SPECS};counts={m:Counter() for m in SPECS};parity={m:0 for m in SPECS}
    receipts={r['record_id']:r for r in prepared['receipts']}
    for r in records:
        rid=r['record_id'];d=extracted/'records'/rid;receipt=receipts[rid]
        if read(d/'COMPLETE.json')!=receipt:raise ValueError('Receipt changed')
        for n,h in receipt['files'].items():
            if sha(d/n)!=h:raise ValueError('Extracted file mismatch')
        ws=read(d/'windows.json')
        with np.load(d/'waves.npz') as z:
            for m in SPECS:
                ids=z[m+'_probe_ids'];probe=z[m+'_probe']
                if m=='wavelet':
                    with np.load(original_signals/'signals_v3'/f'{rid}.npz') as old:
                        expected=old['wavelet_x'][[old_wavelets[int(i)]['index'] for i in ids]]
                elif m=='fusion':
                    actual,spectrum=fusion(probe);np.testing.assert_allclose(spectrum,original_spectrum[ids],rtol=1e-6,atol=1e-6)
                    expected=original[m][ids];probe=actual
                else:expected=original[m][ids]
                np.testing.assert_allclose(probe,expected,rtol=1e-6,atol=1e-6,err_msg=f'Zero-shift baseline parity {rid}/{m}')
                parity[m]+=len(ids)
                if len(ws[m])!=len(z[m]):raise ValueError('Extracted window/array mismatch')
                for local,w in enumerate(ws[m]):allitems[m].append({**r,**w,'_local':local})
                counts[m].update(receipt['models'][m]['counts'])
    write(root/'ZERO_SHIFT_PARITY.json',dict(status='pass',probes=parity,rtol=1e-6,atol=1e-6,scope='first two original windows of every recording, independently reconstructed at original starts'))
    output=root/'data';output.mkdir(exist_ok=False);summaries={}
    for m,items in allitems.items():
        items.sort(key=lambda w:w['original_index']);out=output/m;meta=out/'metadata' if m in ('fenet','hydra','fusion') else out;meta.mkdir(parents=True)
        n=len(items);dim=SPECS[m][2]//SPECS[m][1]
        name={'arcnet':'inputs','arc1':'raw_100khz','rwham':'raw_100khz','wavelet':'waves','fenet':'fenet_250k','hydra':'hydra_50k','fusion':'signed_50k'}[m]
        x=np.lib.format.open_memmap(out/f'{name}.npy',mode='w+',dtype=np.float32,shape=(n,dim))
        locations={}
        for i,w in enumerate(items):locations.setdefault(w['record_id'],[]).append((i,w['_local']))
        for rid,entries in locations.items():
            with np.load(extracted/'records'/rid/'waves.npz') as z:
                dst,src=zip(*entries);x[list(dst)]=z[m][list(src)]
        x.flush()
        if m=='fusion':
            a=np.lib.format.open_memmap(out/'fusion_temporal.npy',mode='w+',dtype=np.float32,shape=(n,1,3,250))
            b=np.lib.format.open_memmap(out/'fusion_spectrum.npy',mode='w+',dtype=np.float32,shape=(n,125))
            for start in range(0,n,2048):a[start:start+2048],b[start:start+2048]=fusion(x[start:start+2048])
            a.flush();b.flush();del a,b
        del x
        clean=[]
        for i,w in enumerate(items):
            clean.append({k:v for k,v in w.items() if k not in ('_local','source_record_original')})
            clean[-1]['global_index']=i
        y=np.asarray([w['label'] for w in clean],dtype=np.int64);assignment=np.asarray([w['outer_test_fold'] for w in clean])
        np.save(meta/'labels.npy',y);write_rows(meta/'windows.jsonl',clean);write_rows(meta/'record_manifest.jsonl',records)
        np.save(meta/'original_indices.npy',np.asarray([w['original_index'] for w in clean],dtype=np.int64))
        for f in range(4):np.savez(meta/f'roles_f{f}.npz',outer_train=np.flatnonzero(assignment!=f),test=np.flatnonzero(assignment==f))
        binding={p.name:sha(p) for p in meta.iterdir() if p.is_file()}
        write(meta/'data_binding.json',dict(files=binding,variant='RCR start only',seed=1))
        if m in ('fenet','hydra','fusion'):
            write(out/'COMPLETE.json',dict(status='complete',label_guard_ms=40,channel_index=6,windows=n,
                  parent_binding_sha256=sha(meta/'data_binding.json'),files={p.name:sha(p) for p in out.glob('*.npy')}))
        _,_,_,_,audit=metadata(meta)
        offset=np.asarray([w['offset_samples'] for w in clean])/2000
        summaries[m]=dict(windows=n,counts=dict(counts[m]),folds=audit,offset_ms_min=float(offset.min()),
                          offset_ms_mean=float(offset.mean()),offset_ms_max=float(offset.max()),
                          original_parent=SPECS[m][0],guard_ms=SPECS[m][3]/2000,metadata_sha256=sha(meta/'data_binding.json'))
        print('ASSEMBLED',m,n,flush=True)
    write(root/'DATA_READY.json',dict(status='complete',models=summaries,zero_shift_parity_sha256=sha(root/'ZERO_SHIFT_PARITY.json')))
