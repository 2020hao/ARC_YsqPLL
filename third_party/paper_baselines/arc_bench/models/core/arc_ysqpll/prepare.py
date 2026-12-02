"""CH6 causal nine-cycle input construction on explicit existing window IDs.

Selection follows the audited project adapter. The final nominal window and
selected current cycle must both satisfy the repository's 40 ms label guard.
Nine history cycles must be available; history is not relabelled as nine
separate decisions. No learned statistics or test scores enter preparation.
"""
import numpy as np
from .streaming import CycleStream
from .causal_window_selection import select_available

class CapturingStream(CycleStream):
    def __init__(self, fs):
        super().__init__(fs)
        self.last_event = {'native': None, 'fallback': None}
        self.recorded = []

    def _append(self, kind, a, b, segment, epoch, available, status):
        result = super()._append(kind, a, b, segment, epoch, available, status)
        result['_event_index'] = len(self.recorded)
        self.recorded.append({'kind': 'pll' if kind == 'native' else 'nominal_20ms_fallback',
            'segment': segment, 'epoch': epoch, 'end_seconds': b/self.fs, 'available_seconds': available})
        self.last_event[kind] = result
        return result

def protected(start, end, label, row, guard=80000):
    if label == 1:
        return start >= row['onset_sample']+guard and end <= row['end_sample']-guard
    return end <= row['onset_sample']-guard or start >= row['end_sample']+guard

def from_record(raw, row, windows):
    stream = CapturingStream(2_000_000)
    by_end = {int(w['start_sample'])+40000:w for w in windows}
    if len(by_end) != len(windows):
        raise ValueError('Duplicate nominal anchors')
    selected_rows = []; arrays = []; audits = []; supports = []
    for a in range(0, len(raw)-stream.chunk_samples+1, stream.chunk_samples):
        _, state = stream.update(raw[a:a+stream.chunk_samples])
        end = stream.raw_count
        if end not in by_end: continue
        w = by_end[end]; clock = state['phase_row']; native = stream.last_event['native']
        chosen = None
        if (clock['phase_usable'] and native is not None
                and native['segment'] == clock['reference_segment']
                and native['epoch'] == clock['reference_epoch']
                and native['stop_sample_exclusive'] <= end
                and native['available_seconds'] <= end/stream.fs+1e-10
                and end/stream.fs-native['stop_sample_exclusive']/stream.fs <= .04+1e-10):
            chosen = native
        elif stream.last_event['fallback'] is not None:
            chosen = stream.last_event['fallback']
        if chosen is None: continue
        audits.append((end/stream.fs, bool(clock['phase_usable']), int(clock['reference_segment']),
                       int(clock['reference_epoch']), chosen['_event_index']))
        if chosen['mask'].shape != (9,) or int(chosen['mask'].sum()) != 9: continue
        start, stop = int(chosen['start_sample']), int(chosen['stop_sample_exclusive'])
        if not protected(start, stop, w['label'], row) or not protected(w['start_sample'], end, w['label'], row): continue
        if chosen['available_seconds'] > end/stream.fs+1e-10 or stop > end:
            raise ValueError('Future samples entered a decision')
        x = chosen['input']
        if x.shape != (9,5,64) or not np.isfinite(x).all(): raise ValueError('Invalid native input')
        selected_rows.append(w); arrays.append(x.copy()); supports.append((start,stop))
    if audits:
        a = np.asarray(audits)
        expected = select_available(stream.recorded, a[:,0], a[:,1].astype(bool), a[:,2].astype(int), a[:,3].astype(int))
        np.testing.assert_array_equal(expected, a[:,4].astype(int))
    if not arrays: raise ValueError('No eligible nine-cycle windows for '+row['record_id'])
    return np.stack(arrays), selected_rows, np.asarray(supports,dtype=np.int64)
