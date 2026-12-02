"""Bind the repository's original public RCR cache to the reviewed 12-load cohort.

No fitted cache, checkpoint or prediction is imported. Preserve partial history
masks, the five active channels and the original label-free dynamic36 summary.
"""
from pathlib import Path
import csv
import time
import numpy as np
from arc_bench.io import read, rows, sha, write, write_rows
from arc_bench.runtime import server_only
from .public_zenodo import metadata, sample_at, support_valid


def validate(root):
    root=Path(root);info=read(root/'COMPLETE.json')
    if (info['status']!='complete' or info['dataset']!='zenodo5501527' or
            info['channel_index']!='C3' or info['label_guard_ms']!=40 or info['folds']!=5):
        raise ValueError('Expected reviewed public C3 / five-fold / 40 ms cache')
    for name,digest in info['files'].items():
        if sha(root/name)!=digest:raise ValueError('Input changed: '+name)
    y=np.load(root/'labels.npy');x=np.load(root/'inputs.npy',mmap_mode='r');g=np.load(root/'groups.npy')
    records=rows(root/'record_manifest.jsonl');windows=rows(root/'windows.jsonl')
    if any(r['target'] in ('halogen','微波炉','台灯','电视') for r in records):raise ValueError('Excluded target')
    if len(records)!=12 or len(y)!=1250 or x.shape!=(len(y),9,5,64) or not np.isfinite(x).all():raise ValueError('Cohort/input shape')
    from arc_bench.models.core.arc_ysqpll.input_checks import history_mask
    if not (root/'mask.npy').exists():raise ValueError('Public history mask is mandatory')
    mask=history_mask(root,len(y));summary=np.load(root/'summary.npy')
    if summary.shape!=(len(y),36) or not np.isfinite(summary).all():raise ValueError('Invalid dynamic summary')
    for j,lag in enumerate((1,2,4,8)):
        np.testing.assert_array_equal(summary[:,32+j],np.all(mask[:,-lag-1:]>0.5,axis=1))
    if len(windows)!=len(y) or not np.array_equal(y,np.array([w['label'] for w in windows])):raise ValueError('Labels/order')
    cover=np.zeros(len(y),np.uint8)
    for f in range(5):
        with np.load(root/f'roles_f{f}.npz') as z:tr=z['outer_train'];te=z['test']
        np.testing.assert_array_equal(np.sort(np.r_[tr,te]),np.arange(len(y)))
        for field in ('record_id','condition_key','source_group'):
            if {windows[i][field] for i in tr}&{windows[i][field] for i in te}:raise ValueError('Outer group leakage')
        np.testing.assert_array_equal(te,np.flatnonzero([w['outer_test_fold']==f for w in windows]))
        cover[te]+=1
    if not np.all(cover==1):raise ValueError('OOF coverage')
    for i,w in enumerate(windows):
        if w['global_index']!=i or w['condition_key']!=g[i]:raise ValueError('Window identity')
        for start,stop in ((w['start_sample'],w['stop_sample_exclusive']),
                           (w['core_cycle_start_sample'],w['core_cycle_stop_sample'])):
            if not support_valid(start,stop-start,w['interval_start_sample'],w['interval_end_sample']):raise ValueError('Current-cycle/nominal label guard')
        if w['core_available_sample']>w['decision_sample'] or w['core_cycle_stop_sample']>w['decision_sample']:
            raise ValueError('Noncausal selected current cycle')
    return info


def bind(root,baseline):
    server_only();root=Path(root);baseline=Path(baseline);source=root/'source';start=time.perf_counter()
    copied=read(source/'SOURCE_COPY.json');protocol=read(source/'phase_hierarchy_protocol.json')
    identities={r['path']:r['sha256'] for r in protocol['identities']}
    for r in copied:
        if sha(source/r['file'])!=r['sha256']:raise ValueError('Source copy hash')
        if r['file'].startswith('cohort/') or r['file']=='dynamic36.npy':
            if identities.get(r['source'])!=r['sha256']:raise ValueError('Upstream frozen input differs')
    parent=baseline/'original/data/arcnet'
    records,windows,y,roles,_=metadata(parent)
    ids=np.array([w['parent_index'] for w in windows],dtype=np.int64)
    table=list(csv.DictReader((source/'cohort/cycles.csv').open()))
    keep=np.load(source/'cohort/keep.npy')
    expected=np.array([i for i in keep if table[i]['appliance']!='halogen'])
    np.testing.assert_array_equal(np.sort(ids),np.sort(expected))
    np.testing.assert_array_equal(y,np.array([int(table[i]['label']) for i in ids]))
    if len(ids)!=1250:raise ValueError('Expected same 1250 decisions as seven public baselines')
    for f,role in enumerate(roles):
        with np.load(source/f'cohort/roles_f{f}.npz') as z:
            for key in ('outer_train','test'):np.testing.assert_array_equal(role[key],np.flatnonzero(np.isin(ids,z[key])))
    a=np.load(source/'cohort/realtime_raw.npy',mmap_mode='r')
    if a.shape!=(len(table),9,8,64):raise ValueError('Unexpected upstream cache shape')
    x=np.array(a[ids,:,:5,:],copy=True);mask=np.load(source/'cohort/realtime_mask.npy')[ids]
    summary=np.load(source/'dynamic36.npy')[ids]
    import torch
    from arc_bench.models.core.arc_ysqpll._source_dynamic_state_net_summary import native_dynamic_summary
    torch.set_num_threads(2)
    with torch.inference_mode():replay=native_dynamic_summary(torch.from_numpy(x),torch.from_numpy(mask)).numpy()
    np.testing.assert_allclose(replay,summary,rtol=1e-5,atol=1e-6)
    ledger={r['record_id']:r for r in records}
    for w in windows:
        row=table[w['parent_index']];origin=ledger[w['record_id']]['time_origin_seconds']
        if row['sample_id']!=w['parent_sample_id'] or row['source_group']!=w['source_group']:raise ValueError('Source identity mismatch')
        w.update(core_cycle_start_sample=sample_at(row['start_seconds'],origin),
            core_cycle_stop_sample=sample_at(row['end_seconds'],origin),
            core_available_sample=sample_at(row['available_seconds'],origin),core_coordinate=row['kind'])
    data=root/'data';data.mkdir(exist_ok=False)
    for name,a in [('inputs',x),('mask',mask),('labels',y),('groups',np.array([w['condition_key'] for w in windows])),
                   ('summary',summary),('keep',ids)]:np.save(data/(name+'.npy'),a)
    for f,role in enumerate(roles):np.savez(data/f'roles_f{f}.npz',**role)
    write_rows(data/'record_manifest.jsonl',records);write_rows(data/'windows.jsonl',windows)
    files={p.name:sha(p) for p in data.iterdir() if p.is_file()}
    write(data/'COMPLETE.json',dict(status='complete',dataset='zenodo5501527',folds=5,channel_index='C3',label_guard_ms=40,
        windows=len(y),files=files,source_copy_sha256=sha(source/'SOURCE_COPY.json'),
        baseline_binding_sha256=sha(parent/'data_binding.json'),public_cache_reused_without_numeric_modification=True))
    validate(data)
    write(root/'DATA_READY.json',dict(status='complete',dataset='zenodo5501527',records=12,windows=len(y),
        classes=np.bincount(y,minlength=2).tolist(),partial_history_windows=int((mask.sum(1)<9).sum()),
        history_mask_counts={str(int(k)):int(v) for k,v in zip(*np.unique(mask.sum(1),return_counts=True))},
        dynamic_summary_max_abs_error=float(np.max(np.abs(replay-summary))),
        same_parent_ids_labels_outer_roles_as_public_baselines=True,seconds=time.perf_counter()-start,
        raw_preprocessing='Original upstream realtime_raw/realtime_mask and label-free dynamic36 cache reused; raw frontend time excluded',
        data_complete_sha256=sha(data/'COMPLETE.json')))
