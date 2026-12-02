"""Source-verified Zenodo 5501527 inputs; no fitting or label inference.

Use the upstream reviewed intervals and retained decision IDs, not its already
phase-organized nine-cycle arrays. Native timestamps are the label coordinate.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import time
import numpy as np
from scipy.signal import firwin, upfirdn, resample_poly
from arc_bench.io import read, rows, sha, write, write_rows
from arc_bench.data.rcr_start import RCRStartClock

FS = 1_000_000
FOLDS = 5
GUARD = 40_000
MODELS = ('arcnet', 'arc1', 'rwham', 'wavelet', 'fenet', 'hydra', 'fusion')
# sample rate, duration; original physical dimensions are preserved.
SPECS = {'arcnet': (10_000, 20_000), 'arc1': (100_000, 20_000),
         'rwham': (100_000, 20_000), 'wavelet': (25_000, 100_000),
         'fenet': (250_000, 20_000), 'hydra': (50_000, 20_000),
         'fusion': (50_000, 20_000)}
EXCLUDED = {'halogen'}


def sample_at(seconds, origin):
    return int(round((float(seconds)-origin)*FS))


def support_valid(start, duration, left, right):
    return start >= left+GUARD and start+duration <= right-GUARD


def load_current(path):
    if not path.name.startswith('C3_') or path.suffix != '.dat':
        raise ValueError('Only original C3 current is a detector input')
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError('Invalid time/current DAT')
    if not np.allclose(np.diff(a[:, 0]), 1/FS, atol=2e-9, rtol=0):
        raise ValueError('Expected native 1 MHz timestamps')
    return a[:, 1].copy(), float(a[0, 0])


def streams(raw):
    # Public acquisition is already 1 MHz: do not apply the self-data 2->1 MHz stage.
    result = {str(rate): resample_poly(raw, 1, FS//rate, window=('kaiser', 5.0))
              for rate in (10_000, 100_000, 25_000)}
    for name, rate, cutoff, values in [('fenet', 250_000, 112_500, raw),
                                      ('fusion', 50_000, 20_000, raw),
                                      ('hydra', 50_000, 20_000, np.abs(raw))]:
        d = FS//rate
        result[name] = upfirdn(firwin(401, cutoff, fs=FS, window=('kaiser', 7.5)),
                              values, down=d)[:(len(raw)+d-1)//d]
    return result


def crop(model, start, signal):
    rate, duration = SPECS[model]; d = FS//rate
    key = model if model in ('fenet', 'hydra', 'fusion') else str(rate)
    x = signal[key][start//d:(start+duration)//d].astype(np.float32)
    if x.shape != (duration//d,) or not np.isfinite(x).all():
        raise ValueError('Invalid fixed-duration input')
    if model == 'arcnet':
        if np.ptp(x) <= 1e-12: raise ValueError('Constant ArcNet crop')
        x = (x-x.min())/np.ptp(x)
    return x


def audit_partition(records, windows, y, tr, te, *, excluded_targets=None):
    if not np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(y))):
        raise ValueError('Outer indices must partition the entire cohort')
    ledger = {r['record_id']: r for r in records}
    excluded_targets = EXCLUDED if excluded_targets is None else set(excluded_targets)
    if len(ledger) != len(records) or any(r['target'] in excluded_targets for r in records):
        raise ValueError('Duplicate/excluded recording')
    for field in ('record_id', 'condition_key', 'source_group'):
        if {windows[i][field] for i in tr} & {windows[i][field] for i in te}:
            raise ValueError('Recording/appliance leakage')
    for ids in (tr, te):
        if set(y[ids].tolist()) != {0, 1}: raise ValueError('Missing binary class')
        for group in {windows[i]['condition_key'] for i in ids}:
            if {int(y[i]) for i in ids if windows[i]['condition_key']==group} != {0,1}:
                raise ValueError('Condition lacks a binary class after support filtering: '+group)
    for i, w in enumerate(windows):
        r = ledger[w['record_id']]
        if r['sample_rate'] != FS or r['channel_index'] != 'C3': raise ValueError('Wrong source')
        if i != w['global_index'] or int(y[i]) != w['label']: raise ValueError('Label order')
        if not support_valid(w['start_sample'], w['duration_samples'],
                             w['interval_start_sample'], w['interval_end_sample']):
            raise ValueError('Window crosses reviewed interval / 40 ms guard')
        if w['stop_sample_exclusive'] != w['start_sample']+w['duration_samples']:
            raise ValueError('Duration changed')
        if w['stop_sample_exclusive'] > w['decision_sample'] or w['start_sample'] % w['decimation']:
            raise ValueError('Sample grid / decision-time violation')
    return dict(train_windows=len(tr), test_windows=len(te),
                recording_and_condition_isolation=True, excluded_targets_absent=True,
                dataset='zenodo5501527', native_sample_rate=FS, channel='C3', label_guard_ms=40)


def metadata(parent):
    parent = Path(parent)
    binding = read(parent/'data_binding.json')
    for n, h in binding['files'].items():
        if sha(parent/n) != h: raise ValueError('Input binding changed: '+n)
    r = rows(parent/'record_manifest.jsonl'); w = rows(parent/'windows.jsonl'); y = np.load(parent/'labels.npy')
    roles = []; audits = []; coverage = np.zeros(len(y), np.uint8)
    assign = np.array([x['outer_test_fold'] for x in w])
    for f in range(FOLDS):
        with np.load(parent/f'roles_f{f}.npz') as z: role = {k:z[k].copy() for k in ('outer_train', 'test')}
        np.testing.assert_array_equal(role['outer_train'], np.flatnonzero(assign != f))
        np.testing.assert_array_equal(role['test'], np.flatnonzero(assign == f))
        excluded = () if binding.get('cohort') == 'public13_1357' else EXCLUDED
        audits.append(audit_partition(r, w, y, role['outer_train'], role['test'], excluded_targets=excluded))
        coverage[role['test']] += 1; roles.append(role)
    if not np.all(coverage == 1): raise ValueError('Incomplete OOF partition')
    return r, w, y, roles, audits


def assemble_variant(root, variant, records, *, full_public=False):
    base = root/variant; reports = {}
    for model in MODELS:
        parent = base/'data'/model
        meta = parent/'metadata' if model in ('fenet', 'hydra', 'fusion') else parent
        meta.mkdir(parents=True, exist_ok=False)
        ws = []; waves = []
        for r in records:
            d = root/'prepared_records'/r['record_id']
            ws.extend(rows(d/f'{variant}_{model}.jsonl'))
            with np.load(d/'waves.npz') as z: waves.append(z[variant+'_'+model])
        x = np.concatenate(waves); y = np.array([w['label'] for w in ws], dtype=np.int64)
        for i, w in enumerate(ws): w['global_index'] = i
        if len({w['parent_index'] for w in ws}) != len(ws): raise ValueError('Duplicate parent decisions')
        write_rows(meta/'windows.jsonl', ws); write_rows(meta/'record_manifest.jsonl', records)
        np.save(meta/'labels.npy', y); np.save(meta/'original_indices.npy', np.array([w['parent_index'] for w in ws]))
        assign = np.array([w['outer_test_fold'] for w in ws]); names = ['windows.jsonl','record_manifest.jsonl','labels.npy','original_indices.npy']
        for f in range(FOLDS):
            np.savez(meta/f'roles_f{f}.npz', outer_train=np.flatnonzero(assign!=f), test=np.flatnonzero(assign==f))
            names.append(f'roles_f{f}.npz')
        if model == 'arcnet': np.save(parent/'inputs.npy', x); names.append('inputs.npy')
        elif model in ('arc1','rwham'): np.save(parent/'raw_100khz.npy',x); names.append('raw_100khz.npy')
        elif model == 'wavelet': np.save(parent/'waves.npy',x); names.append('waves.npy')
        elif model == 'fenet': np.save(parent/'fenet_250k.npy',x)
        elif model == 'hydra': np.save(parent/'hydra_50k.npy',x)
        else:
            from .rcr_assemble import fusion
            temporal, spectrum = fusion(x)
            np.save(parent/'fusion_temporal.npy',temporal); np.save(parent/'fusion_spectrum.npy',spectrum)
        write(meta/'data_binding.json',dict(files={n:sha(meta/n) for n in names},
              cohort='public13_1357' if full_public else 'historical_public12_1250'))
        _, _, _, _, audits = metadata(meta)
        if meta != parent:
            write(parent/'COMPLETE.json',dict(status='complete',label_guard_ms=40,channel_index='C3',
                windows=len(y),parent_binding_sha256=sha(meta/'data_binding.json'),
                files={p.name:sha(p) for p in parent.glob('*.npy')}))
        reports[model] = dict(windows=len(y),classes=np.bincount(y,minlength=2).tolist(),folds=audits,
                             alignment_counts=dict(Counter(w['alignment'] for w in ws)))
    write(base/'DATA_READY.json',dict(status='complete',variant=variant,models=reports,source_sha256=sha(root/'source/SOURCE_COPY.json')))


def prepare(root, *, full_public=False, variants=('rcr_start', 'original')):
    root=Path(root);source=root/'source';started=time.perf_counter()
    if (root/'PREPARED.json').exists(): raise FileExistsError('Preserve existing preparation')
    for row in read(source/'SOURCE_COPY.json'):
        if sha(source/row['file']) != row['sha256']: raise ValueError('Source copy changed')
    table=list(csv.DictReader((source/'cohort/cycles.csv').open()))
    keep=np.load(source/'cohort/keep.npy'); keep_set=set(keep.tolist()); coverage=Counter()
    for f in range(FOLDS):
        with np.load(source/f'cohort/roles_f{f}.npz') as z:
            tr=z['outer_train'];te=z['test']
            if set(tr)&set(te) or set(tr)|set(te)!=keep_set:raise ValueError('Upstream role binding')
            if any(int(table[i]['fold'])!=f for i in te):raise ValueError('Upstream fold IDs differ')
            coverage.update(te.tolist())
    if set(coverage)!=keep_set or set(coverage.values())!={1}:raise ValueError('Upstream coverage')
    if not variants or not set(variants) <= {'rcr_start', 'original'}:raise ValueError('Invalid variants')
    excluded_targets = set() if full_public else EXCLUDED
    expected_records, expected_windows = (13, 1357) if full_public else (12, 1250)
    selected=[(int(i),table[int(i)]) for i in keep if table[int(i)]['appliance'] not in excluded_targets]
    if len(selected)!=expected_windows:raise ValueError('Unexpected reviewed parent cohort')
    if full_public and np.bincount([int(r['label']) for _,r in selected],minlength=2).tolist()!=[794,563]:
        raise ValueError('The full public cohort must have 794 normal and 563 arc windows')
    excluded=[dict(parent_index=int(i),**table[int(i)]) for i in keep if table[int(i)]['appliance'] in excluded_targets]
    write_rows(root/'excluded_targets.jsonl',excluded);records=[];source_receipts=[]
    download={x['file']:x for x in read(source/'raw/download_complete.json')['files']}
    for filename in sorted({r['source_group'] for _,r in selected}):
        entries=[(i,r) for i,r in selected if r['source_group']==filename]
        path=source/'raw'/filename
        if sha(path)!=download[filename]['sha256']:raise ValueError('Original downloaded current changed')
        raw,origin=load_current(path);rid=Path(filename).stem
        folds={int(r['fold']) for _,r in entries}
        if len(folds)!=1:raise ValueError('Recording crosses upstream folds')
        record=dict(record_id=rid,source_group=filename,target=entries[0][1]['appliance'],
            condition_key=entries[0][1]['condition_key'],sample_rate=FS,channel_index='C3',
            source_sha256=sha(path),samples=len(raw),time_origin_seconds=origin,outer_test_fold=next(iter(folds)))
        records.append(record); signal=streams(raw);clock=RCRStartClock(fs=FS)
        selector=clock.consume(raw) if 'rcr_start' in variants else None
        out=root/'prepared_records'/rid;out.mkdir(parents=True,exist_ok=False)
        arrays={};rejections=[];counts={}
        for variant in variants:
            for model,(rate,duration) in SPECS.items():
                d=FS//rate; ws=[];xx=[]
                for parent_index,row in entries:
                    decision=sample_at(row['anchor_seconds'],origin)
                    # Original wavelet protocol uses non-overlapping 100 ms nominal windows.
                    if model=='wavelet' and decision%100000:continue
                    nominal=decision-duration
                    if nominal%d:raise ValueError('Upstream nominal anchor off model grid')
                    left=sample_at(row['interval_start'],origin);right=sample_at(row['interval_end'],origin)
                    if not support_valid(nominal,duration,left,right):
                        rejections.append(dict(variant=variant,model=model,parent_index=parent_index,reason='nominal_full_support_guard'));continue
                    selection=selector.select(nominal,duration,d) if variant=='rcr_start' else dict(
                        start_sample=nominal,stop_sample_exclusive=decision,decision_sample=decision,
                        decimation=d,alignment='original',offset_samples=0,fallback_reason=None)
                    start=selection['start_sample']
                    if not support_valid(start,duration,left,right):
                        rejections.append(dict(variant=variant,model=model,parent_index=parent_index,reason='shifted_full_support_guard',**selection));continue
                    flat=signal['10000'][start//100:start//100+duration//100]
                    if len(flat)!=duration//100 or np.any(np.ptp(flat.reshape(-1,200),axis=1)<=1e-12):
                        rejections.append(dict(variant=variant,model=model,parent_index=parent_index,reason='constant_window'));continue
                    xx.append(crop(model,start,signal))
                    ws.append(dict(record_id=rid,source_group=filename,condition_key=record['condition_key'],target=record['target'],
                        outer_test_fold=record['outer_test_fold'],parent_index=parent_index,parent_sample_id=row['sample_id'],
                        label=int(row['label']),original_start_sample=nominal,duration_samples=duration,
                        interval_start_sample=left,interval_end_sample=right,label_guard_samples=GUARD,**selection))
                arrays[variant+'_'+model]=np.asarray(xx,dtype=np.float32).reshape(-1,duration//d)
                write_rows(out/f'{variant}_{model}.jsonl',ws);counts[variant+'_'+model]=len(ws)
        np.savez_compressed(out/'waves.npz',**arrays);write_rows(out/'rejections.jsonl',rejections)
        fields=('available_sample','estimate_time_s','phase_rad','phase_usable','reference_segment','reference_epoch')
        np.savez_compressed(out/'clock.npz',**{k:np.asarray([r[k] for r in clock.rows]) for k in fields})
        write(out/'events.json',clock.events)
        source_receipts.append(dict(record=record,counts=counts,files={p.name:sha(p) for p in out.iterdir()}))
        write(root/'preparation_progress.json',dict(records_done=len(records),total=expected_records,current=rid,counts=counts))
        print('PUBLIC_RECORD',len(records),rid,counts,flush=True)
    # RCR inputs become available first. Original adapters share exactly the same reviewed source binding.
    if len(records)!=expected_records:raise ValueError('Unexpected recording count')
    for variant in variants:assemble_variant(root,variant,records,full_public=full_public)
    write(root/'PREPARED.json',dict(status='complete',records=expected_records,excluded_records=sorted(excluded_targets),
        parent_anchors=expected_windows,source_protocol_anchors=1357,folds=5,guard_ms=40,source_receipts=source_receipts,
        seconds=time.perf_counter()-started,source_copy_sha256=sha(source/'SOURCE_COPY.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();prepare(a.root)
