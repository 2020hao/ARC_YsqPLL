"""Bind unchanged original backbone inputs to a causal RCR dynamic side branch.

No labels enter the RCR tracker or feature equations. Labels are used only for
support/guard checks. Both output arms use exactly the same retained windows.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import numpy as np
from scipy.signal import firwin, kaiserord, upfirdn
from arc_bench.io import read, rows, sha, write, write_rows
from arc_bench.engines.correction_protocol import MODELS, DATASETS, partition, inner_splits, selection_split

ARRAYS = {
    'arcnet': ('inputs',), 'arc1': ('raw_100khz',), 'rwham': ('raw_100khz',),
    'wavelet': ('waves',), 'fenet': ('fenet_250k',), 'hydra': ('hydra_50k',),
    'fusion': ('fusion_temporal', 'fusion_spectrum'),
}


def isolation_groups(windows, records):
    """Keep physical sources together even within an outer-training partition."""
    parent = {r['condition_key']: r['condition_key'] for r in records}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]];key = parent[key]
        return key
    owners = {}
    for r in records:
        key = r['condition_key']
        identities = [('record', r['record_id'])]
        for name in ('source_group', 'physical_run_id', 'trial_id', 'source_id'):
            if r.get(name):identities.append((name, str(r[name])))
        identities.extend(('source_path', s['path']) for s in r.get('source_record_original', []))
        for identity in identities:
            if identity in owners:
                a, b = find(key), find(owners[identity]);parent[max(a, b)] = min(a, b)
            else:owners[identity] = key
    return np.asarray([find(w['condition_key']) for w in windows])


def public_sources(prepared):
    prepared = Path(prepared)
    receipt = read(prepared/'PREPARED.json')
    if receipt['records'] != 13 or receipt['parent_anchors'] != 1357 or receipt['excluded_records']:
        raise ValueError('Regenerate full public13 inputs in a new directory; public12 is historical')
    result = {}
    for m in MODELS:
        p = prepared/'original/data'/m
        result[m] = dict(metadata=str(p/'metadata' if m in ('fenet', 'hydra', 'fusion') else p),
                         arrays={name: str(p/(name+'.npy')) for name in ARRAYS[m]})
    return result


def load_source(spec, model, dataset):
    meta = Path(spec['metadata'])
    windows = rows(meta/'windows.jsonl')
    records = rows(Path(spec.get('record_manifest', str(meta/'record_manifest.jsonl'))))
    labels_path = Path(spec.get('labels', str(meta/'labels.npy')))
    labels = np.load(labels_path, allow_pickle=False)
    if not np.array_equal(labels, [w['label'] for w in windows]):
        raise ValueError('Source labels/order differ from window manifest')
    for receipt_name in ('data_binding.json',):
        if (meta/receipt_name).exists():
            for name, digest in read(meta/receipt_name)['files'].items():
                if sha(meta/name) != digest:raise ValueError('Source binding changed: '+name)
    ledger = {r['record_id']: r for r in records}
    if len(ledger) != len(records):raise ValueError('Duplicated recording')
    if dataset == 'self':
        from .prepare import check_membership
        check_membership(records, allow_background_overlap=True)
        if any(r['channel_index'] != 6 for r in records):raise ValueError('CH6 required')
    elif len(records) != 13 or not any(r['target'] == 'halogen' for r in records):
        raise ValueError('Full public13, including halogen, required')
    clean = []
    duration_ms = 100 if model == 'wavelet' else 20
    for i, w in enumerate(windows):
        r = ledger[w['record_id']]
        fs = 2_000_000 if dataset == 'self' else 1_000_000
        start = int(w['start_sample'])
        duration = fs * duration_ms // 1000
        if w.get('alignment', 'original') != 'original' or int(w.get('offset_samples', 0)) != 0:
            raise ValueError('Correction requires original backbone windows, not RCR-start inputs')
        if w.get('duration_samples', duration) != duration:
            raise ValueError('Backbone window duration changed')
        decision = int(w.get('decision_sample', start + duration))
        if decision != start + duration or decision % (fs//500):
            raise ValueError('Original window must end on a 2 ms causal decision boundary')
        if w.get('condition_key', r['condition_key']) != r['condition_key'] or int(w.get('outer_test_fold', r['outer_test_fold'])) != int(r['outer_test_fold']):
            raise ValueError('Window and recording membership disagree')
        # Verify inherited labels again; do not silently recalculate or change them.
        if dataset == 'public':
            if not (start >= w['interval_start_sample']+40000 and decision <= w['interval_end_sample']-40000):
                raise ValueError('Public backbone label guard changed')
        else:
            guard = int(w.get('label_guard_samples', 80000 if model in ('fenet', 'hydra', 'fusion') else 2000))
            expected = 1 if start >= r['onset_sample']+guard and decision <= r['end_sample']-guard else 0 if decision <= r['onset_sample']-guard or start >= r['end_sample']+guard else None
            if expected != int(labels[i]):raise ValueError('Self backbone label guard changed')
        clean.append({**w, 'source_global_index': i, 'start_sample': start,
                      'duration_samples': duration, 'decision_sample': decision,
                      'condition_key': r['condition_key'],
                      'outer_test_fold': int(r['outer_test_fold']),
                      'source_group': r.get('source_group', r['record_id'])})
    groups = np.array([w['condition_key'] for w in clean])
    record_ids = np.array([w['record_id'] for w in clean])
    folds = np.array([w['outer_test_fold'] for w in clean])
    for f in range(DATASETS[dataset]):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        partition(tr, te, groups, record_ids)
        if (meta/f'roles_f{f}.npz').exists():
            with np.load(meta/f'roles_f{f}.npz') as role:
                np.testing.assert_array_equal(role['outer_train'], tr)
                np.testing.assert_array_equal(role['test'], te)
    arrays = dict(spec['arrays'])
    required = ('images',) if model == 'wavelet' and 'images' in arrays else ARRAYS[model]
    if set(arrays) != set(required):raise ValueError('Unexpected source arrays: '+model)
    binding = {}
    for name, path in arrays.items():
        p = Path(path).resolve()
        a = np.load(p, mmap_mode='r', allow_pickle=False)
        if len(a) != len(labels):raise ValueError('Array and window count differ')
        binding[name] = dict(path=str(p), sha256=sha(p), shape=list(a.shape))
    shape = {'arcnet': (200,), 'arc1': (2000,), 'rwham': (2000,), 'wavelet': (2500,),
             'fenet': (5000,), 'hydra': (1000,), 'fusion': (1, 3, 250)}
    first = required[0]
    expected_shape = (20, 100, 100, 3) if first == 'images' else shape[model]
    if tuple(binding[first]['shape'][1:]) != expected_shape:raise ValueError('Backbone input dimensions changed')
    if model == 'fusion' and tuple(binding['fusion_spectrum']['shape'][1:]) != (125,):raise ValueError('Fusion spectrum dimensions')
    return records, clean, labels, binding


def protected(event, window, record, dataset):
    # Dynamics use repository's 40 ms current-cycle guard. Backbone labels retain
    # their existing support rules; any added dynamic exclusion is reported.
    scale = 2 if dataset == 'self' else 1
    start, stop = int(event['start_sample'])*scale, int(event['stop_sample_exclusive'])*scale
    guard = 40_000 * scale
    if dataset == 'public':
        return start >= window['interval_start_sample']+guard and stop <= window['interval_end_sample']-guard
    if window['label'] == 1:
        return start >= record['onset_sample']+guard and stop <= record['end_sample']-guard
    return stop <= record['onset_sample']-guard or start >= record['end_sample']+guard


def record_dynamics(raw, origin, requested):
    from arc_bench.models.core.arc_ysqpll.streaming import CycleStream
    class Capture(CycleStream):
        def __init__(self):
            super().__init__(1_000_000, origin_seconds=origin)
            self.latest = {'native': None, 'fallback': None}
        def _append(self, kind, *args):
            value = super()._append(kind, *args)
            self.latest[kind] = value
            return value
    stream = Capture()
    requested = set(requested)
    for start in range(0, min(len(raw), max(requested)), stream.chunk_samples):
        if start+stream.chunk_samples > len(raw):break
        _, state = stream.update(raw[start:start+stream.chunk_samples])
        end = stream.raw_count
        if end not in requested:continue
        phase = state['phase_row']; candidate = stream.latest['native']
        valid = (phase['phase_usable'] and candidate is not None
                 and candidate['segment'] == phase['reference_segment']
                 and candidate['epoch'] == phase['reference_epoch']
                 and candidate['available_seconds'] <= end/stream.fs+1e-10
                 and 0 <= end-candidate['stop_sample_exclusive'] <= 40_000)
        event = candidate if valid else stream.latest['fallback']
        if event is not None and (event['available_seconds'] > end/stream.fs+1e-10
                                  or event['stop_sample_exclusive'] > end):
            raise ValueError('Future dynamic support')
        yield end, event


def bind(root, dataset, specs, raw_root, dynamic_cache=None):
    from arc_bench.runtime import server_only
    server_only()
    from .repository_inputs import read_current
    from .public_zenodo import load_current
    from arc_bench.models.core.arc_ysqpll._source_dynamic_state_net_summary import native_dynamic_summary
    import torch
    root, raw_root = Path(root), Path(raw_root)
    if dataset not in DATASETS or set(specs) != set(MODELS):raise ValueError('Seven models and known dataset required')
    dest = root/'data'/dataset
    if dynamic_cache is not None:
        from arc_bench.engines.corrected_seven import source_hashes
        if read(Path(dynamic_cache)/'CODE.json') != source_hashes():raise ValueError('Remote cache source mismatch')
    dest.mkdir(parents=True, exist_ok=False)
    sources = {m: load_source(specs[m], m, dataset) for m in MODELS}
    ledger, jobs = {}, defaultdict(list)
    for m, (records, windows, _, _) in sources.items():
        for r in records:
            if r['record_id'] in ledger:
                previous = ledger[r['record_id']]
                keys = ('condition_key', 'outer_test_fold', 'target', 'channel_index', 'samples',
                        'source_header_sha256', 'source_sha256', 'onset_sample', 'end_sample')
                if any(previous.get(k) != r.get(k) for k in keys):
                    raise ValueError('Conflicting raw record identity between models')
            ledger[r['record_id']] = r
        for w in windows:jobs[w['record_id']].append((m, w))
    selected = {m: [] for m in MODELS}; values = {m: [] for m in MODELS}; rejected = []
    raw_receipts = []
    for rid, entries in jobs.items():
        record = ledger[rid]; scale = 2 if dataset == 'self' else 1
        if dynamic_cache is not None:
            if dataset != 'self':raise ValueError('Remote continuous cache is self-only')
            cache = Path(dynamic_cache)/rid
            receipt = read(cache/'READY.json')
            if receipt['record'] != record or receipt['code_sha256'] != sha(Path(__file__)):
                raise ValueError('Continuous cache identity/code changed')
            for name, digest in receipt['files'].items():
                if sha(cache/name) != digest:raise ValueError('Continuous cache changed')
            raw_hash = receipt['source_channel_sha256']
        elif dataset == 'self':
            raw = read_current(record, raw_root); origin = 0.
            raw_hash = hashlib.sha256(raw.tobytes()).hexdigest()
            # Same causal 103-tap conversion as the repository 1 MHz branch.
            taps, beta = kaiserord(80, (500000-400000)/1000000);taps += 1-taps%2
            raw = upfirdn(firwin(taps, 450000, fs=2000000, window=('kaiser', beta)), raw, down=2)
            raw = raw[:(record['samples']+1)//2]
        else:
            path = raw_root/record['source_group']
            raw_hash = sha(path)
            if raw_hash != record['source_sha256']:raise ValueError('Public source changed')
            raw, origin = load_current(path)
            if origin != record['time_origin_seconds']:raise ValueError('Timestamp origin changed')
        anchors = defaultdict(list)
        for m, w in entries:anchors[w['decision_sample']//scale].append((m, w))
        seen = set()
        if dynamic_cache is not None:
            events = rows(cache/'events.jsonl')
            summaries = np.load(cache/'summaries.npy', allow_pickle=False)
            if receipt['anchors'] != sorted(anchors) or len(events) != len(summaries):
                raise ValueError('Cached decision boundaries differ')
            stream = ((v['anchor'], v['event'], summaries[i]) for i,v in enumerate(events))
        else:
            stream = ((anchor,event,None) for anchor,event in record_dynamics(raw, origin, anchors))
        for anchor, event, cached_summary in stream:
            seen.add(anchor)
            if event is not None:
                if cached_summary is not None:
                    summary = cached_summary
                    if summary.shape != (36,) or not np.isfinite(summary).all():raise ValueError('Invalid dynamic cache')
                else:
                    with torch.no_grad():
                        summary = native_dynamic_summary(torch.from_numpy(event['input'][None]),
                                                         torch.from_numpy(event['mask'][None]))[0].numpy()
            for m, w in anchors[anchor]:
                if event is None or not protected(event, w, record, dataset):
                    rejected.append(dict(model=m, record_id=rid, source_index=w['source_global_index'],
                                         reason='no_causal_event' if event is None else 'dynamic_cycle_40ms_guard'))
                    continue
                selected[m].append({**w, 'dynamic_coordinate': event['coordinate'],
                    'dynamic_start_sample': int(event['start_sample'])*scale,
                    'dynamic_stop_sample': int(event['stop_sample_exclusive'])*scale,
                    'dynamic_available_sample': int(round(event['available_seconds']*1_000_000))*scale,
                    'dynamic_history_cycles': int(event['history_cycles'] if cached_summary is not None else event['mask'].sum())})
                values[m].append(summary.copy())
        if seen != set(anchors):raise ValueError('Unprocessed decision boundary')
        raw_receipts.append(dict(record_id=rid, source_channel_or_dat_sha256=raw_hash))
        write(dest/'progress.json',dict(records_done=len(raw_receipts), records_total=len(jobs)))
    reports = {}
    for m in MODELS:
        out = dest/m;out.mkdir()
        order = np.argsort([w['source_global_index'] for w in selected[m]])
        ws = [selected[m][i] for i in order]
        if not ws:raise ValueError('No retained data: '+m)
        x = np.asarray(values[m], np.float32)[order]
        for i, w in enumerate(ws):w['global_index'] = i
        y = np.array([w['label'] for w in ws]);g = np.array([w['condition_key'] for w in ws])
        r = np.array([w['record_id'] for w in ws]);folds = np.array([w['outer_test_fold'] for w in ws])
        isolated = isolation_groups(ws, sources[m][0])
        for name, array in [('dynamic', x), ('labels', y), ('groups', g), ('records', r),
                            ('isolation_groups', isolated),
                            ('source_indices', np.array([w['source_global_index'] for w in ws]))]:
            np.save(out/(name+'.npy'), array)
        write_rows(out/'windows.jsonl', ws)
        for f in range(DATASETS[dataset]):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            partition(tr, te, isolated, r)
            splits = inner_splits(tr, y, isolated, r, f)
            a, b, c = selection_split(splits[0], isolated, r, f)
            for ids in (tr, te, b, c):
                for key in np.unique(g[ids]):
                    if set(y[ids[g[ids] == key]]) != {0, 1}:raise ValueError('Retained group lost a class')
            np.savez(out/f'roles_f{f}.npz', outer_train=tr, test=te, inner0_train=splits[0][0],
                     inner0_held=splits[0][1], inner1_train=splits[1][0], inner1_held=splits[1][1],
                     selection_a=a, selection_b=b, selection_c=c)
        write(out/'arrays.json', sources[m][3])
        reports[m] = dict(original_windows=len(sources[m][1]), retained_windows=len(ws),
                           dynamic_coordinates=dict(Counter(w['dynamic_coordinate'] for w in ws)),
                           partial_history=sum(w['dynamic_history_cycles'] < 9 for w in ws))
        write(out/'READY.json', dict(status='ready', dataset=dataset, model=m, seed=1,
              source_protocol='original backbone inputs plus causal RCR side branch',
              files={p.name: sha(p) for p in out.iterdir() if p.is_file()}, coverage=reports[m]))
    write_rows(dest/'rejections.jsonl', rejected)
    write(dest/'READY.json', dict(dataset=dataset, models=reports, raw_sources=raw_receipts,
                                  allowed_background_overlap_across_targets=(dataset == 'self')))


def validate(data):
    data = Path(data); receipt = read(data/'READY.json')
    for name, digest in receipt['files'].items():
        if sha(data/name) != digest:raise ValueError('Prepared input changed: '+name)
    for name, spec in read(data/'arrays.json').items():
        if sha(Path(spec['path'])) != spec['sha256']:raise ValueError('Backbone source changed: '+name)
    return receipt
