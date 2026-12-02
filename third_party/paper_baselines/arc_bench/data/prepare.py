"""Materialize the explicit historical four-fold protocol from audited signals.

This command never invents new folds. The current historical configuration
explicitly allows a background combination across different target loads.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from ..io import rows, read, sha, write, write_rows
from .manifest import EXCLUDED

def check_membership(records, allow_background_overlap=False):
    if len({r['record_id'] for r in records}) != len(records):
        raise ValueError('Duplicate recording')
    owners = defaultdict(set)
    for r in records:
        if r['target'] in EXCLUDED or r['channel_index'] != 6 or r['sample_rate'] != 2_000_000:
            raise ValueError('Invalid target/channel/rate')
        f = r['outer_test_fold']
        if f not in range(4):
            raise ValueError('Invalid fold')
        key = json.dumps([r['target'], sorted(r['backgrounds'])], ensure_ascii=False, separators=(',', ':'))
        if key != r['condition_key']:
            raise ValueError('Condition identity mismatch')
        owners[('condition', key)].add(f)
        owners[('record', r['record_id'])].add(f)
        for field in ('physical_run_id', 'trial_id', 'source_id'):
            if r.get(field): owners[(field, str(r[field]))].add(f)
        for source in r.get('source_record_original', []):
            owners[('source', source['path'])].add(f)
        if not allow_background_overlap:
            owners[('background', tuple(sorted(r['backgrounds'])))].add(f)
    if any(len(v) != 1 for v in owners.values()):
        raise ValueError('Recording, physical source or condition crosses folds')

def audit_partition(records, windows, labels, train, test):
    if len(records) != 450:
        raise ValueError('Historical configuration expects 450 recordings')
    check_membership(records, allow_background_overlap=True)
    source = {r['record_id']: r for r in records}
    if not np.array_equal(np.sort(np.r_[train, test]), np.arange(len(labels))):
        raise ValueError('Indices must partition all windows exactly once')
    owners = defaultdict(set)
    for part, indices in enumerate((train, test)):
        if set(np.unique(labels[indices])) != {0, 1}:
            raise ValueError('Both classes required')
        for i in indices:
            w = windows[int(i)]; r = source[w['record_id']]
            if w['global_index'] != i or w['label'] != labels[i]:
                raise ValueError('Window order/label mismatch')
            start = w['start_sample']; stop = start + 40000
            expected = 1 if start >= r['onset_sample'] + 2000 and stop <= r['end_sample'] - 2000 else 0 if stop <= r['onset_sample'] - 2000 or start >= r['end_sample'] + 2000 else None
            if expected != w['label']:
                raise ValueError('Label boundary mismatch')
            owners[('record', w['record_id'])].add(part)
            owners[('condition', r['condition_key'])].add(part)
    if any(len(v) != 1 for v in owners.values()):
        raise ValueError('Recording/condition leakage')
    return {'train_windows': len(train), 'test_windows': len(test), 'recording_and_condition_isolation': True,
            'background_overlap_across_targets': 'explicit historical exception', 'excluded_targets_absent': True}

def metadata(parent):
    parent = Path(parent)
    binding = read(parent / 'data_binding.json')
    for name, expected in binding['files'].items():
        if sha(parent / name) != expected:
            raise ValueError('Input hash mismatch: ' + name)
    records = rows(parent / 'record_manifest.jsonl'); windows = rows(parent / 'windows.jsonl')
    y = np.load(parent / 'labels.npy'); roles = []; audits = []
    coverage = np.zeros(len(y), dtype=np.int8)
    for f in range(4):
        with np.load(parent / f'roles_f{f}.npz') as z:
            role = {k: z[k].copy() for k in z.files}
        audits.append(audit_partition(records, windows, y, role['outer_train'], role['test']))
        coverage[role['test']] += 1; roles.append(role)
    if not np.all(coverage == 1):
        raise ValueError('OOF coverage mismatch')
    return records, windows, y, roles, audits

def assemble(manifest, source, parent):
    """Rebuild arrays in the same historical split/record/window order."""
    source = Path(source); parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=False)
    records = rows(manifest); check_membership(records, allow_background_overlap=True)
    receipts = {r['record_id']: r for r in read(source / 'signals_manifest.json')}
    ordered = sorted(records, key=lambda r: (['train', 'validation', 'test'].index(r['historical_split']), r['record_id']))
    windows = []; counts = defaultdict(int)
    for r in ordered:
        p = source / 'signals_v3' / (r['record_id'] + '.npz')
        if sha(p) != receipts[r['record_id']]['sha256']:
            raise ValueError('Signal cache hash mismatch')
        with np.load(p) as z:
            if not np.array_equal(z['arcnet_y'], z['base100k_y']) or not np.array_equal(z['arcnet_start'], z['base100k_start']):
                raise ValueError('20 ms model window identity differs')
            for j, (label, start) in enumerate(zip(z['arcnet_y'], z['arcnet_start'])):
                part = r['historical_split']
                windows.append({**{k: r[k] for k in ['record_id', 'folder', 'target', 'background_combo_id', 'condition_key', 'outer_test_fold', 'historical_split']},
                    'label': int(label), 'start_sample': int(start), 'window_index': j, 'variant': 0,
                    'global_index': len(windows), 'historical_array_index': counts[part]})
                counts[part] += 1
    y = np.array([w['label'] for w in windows], dtype=np.int64)
    inputs = np.lib.format.open_memmap(parent/'inputs.npy', mode='w+', dtype=np.float32, shape=(len(y), 200))
    raw = np.lib.format.open_memmap(parent/'raw_100khz.npy', mode='w+', dtype=np.float32, shape=(len(y), 2000))
    offset = 0
    for r in ordered:
        with np.load(source/'signals_v3'/(r['record_id']+'.npz')) as z:
            n = len(z['arcnet_y']); inputs[offset:offset+n] = z['arcnet_x']; raw[offset:offset+n] = z['base100k_x']; offset += n
    inputs.flush(); raw.flush(); del inputs, raw
    np.save(parent/'labels.npy', y); write_rows(parent/'record_manifest.jsonl', records); write_rows(parent/'windows.jsonl', windows)
    assignment = np.array([w['outer_test_fold'] for w in windows])
    for f in range(4):
        tr = np.flatnonzero(assignment != f); te = np.flatnonzero(assignment == f)
        audit_partition(records, windows, y, tr, te)
        np.savez(parent/f'roles_f{f}.npz', outer_train=tr, test=te)
    names = ['record_manifest.jsonl', 'windows.jsonl', 'labels.npy', 'inputs.npy', 'raw_100khz.npy'] + [f'roles_f{f}.npz' for f in range(4)]
    write(parent/'data_binding.json', {'files': {n: sha(parent/n) for n in names}, 'validation': 'none', 'records': len(records), 'windows': len(y)})

def prepare_rpm(parent, root):
    from ..models.baselines.rwham.preprocessing import rpm
    _, _, y, _, audit = metadata(parent)
    out = Path(root)/'rwham'/'data'; out.mkdir(parents=True, exist_ok=False)
    raw = np.load(Path(parent)/'raw_100khz.npy', mmap_mode='r')
    images = np.lib.format.open_memmap(out/'images.npy', mode='w+', dtype=np.uint8, shape=(len(y), 100, 100))
    for i in range(len(y)): images[i] = rpm(raw[i])
    images.flush(); del images
    write(out/'summary.json', {'images_sha256': sha(out/'images.npy'), 'windows': len(y), 'group_audit': audit})
