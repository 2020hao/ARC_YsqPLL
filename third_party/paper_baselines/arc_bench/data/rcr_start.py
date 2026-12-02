"""RCR clock and fixed-rate, fixed-duration start alignment.

The current reference and tracker are exactly those of core.CycleStream. Only
timestamps are interpolated, never current samples. No labels enter selection.
The nominal right edge is the decision time; a selected window ends no later.
"""
from bisect import bisect_right
import numpy as np
from scipy.signal import butter, firwin, sosfilt, upfirdn


class RCRStartClock:
    def __init__(self, fs=2_000_000):
        from ..models.core.arc_ysqpll.rcr_cycle_v2 import CycleRCR
        if fs not in (1_000_000, 2_000_000):
            raise ValueError('Native acquisition must be 1 or 2 MHz')
        self.fs = fs
        self.chunk = fs // 500
        self.down = fs // 50_000
        self.fir = firwin(int(fs * .0004) + 1, 20_000, fs=fs, window=('kaiser', 7.5))
        self.history = np.zeros(len(self.fir) - 1)
        self.lp = butter(2, 800, fs=50_000, output='sos')
        self.state = np.zeros((len(self.lp), 2))
        self.tracker = CycleRCR()
        self.count = 0
        self.rows = []
        self.events = []
        self.previous = None

    def update(self, raw):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (self.chunk,) or not np.isfinite(raw).all():
            raise ValueError('One finite 2 ms acquisition chunk required')
        joined = np.r_[self.history, raw]
        offset = len(self.history) // self.down
        low = upfirdn(self.fir, joined, down=self.down)[offset:offset + len(raw)//self.down]
        self.history = joined[-len(self.history):].copy()
        lp, self.state = sosfilt(self.lp, low, zi=self.state)
        row, = self.tracker.update(lp[::10])
        self.count += len(raw)
        row = dict(row, available_sample=self.count)
        prev = self.previous
        if (prev is not None and row['phase_usable'] and prev['phase_usable']
                and row['reference_segment'] == prev['reference_segment']
                and row['reference_epoch'] == prev['reference_epoch']
                and row['phase_rad'] > prev['phase_rad']):
            lo = int(np.floor(prev['phase_rad'] / (2*np.pi))) + 1
            hi = int(np.floor(row['phase_rad'] / (2*np.pi)))
            for turn in range(lo, hi+1):
                boundary = float(np.interp(turn*2*np.pi,
                    [prev['phase_rad'], row['phase_rad']],
                    [prev['estimate_time_s'], row['estimate_time_s']]))
                self.events.append(dict(time_s=boundary, available_sample=self.count,
                    segment=row['reference_segment'], epoch=row['reference_epoch']))
        self.previous = row
        self.rows.append(row)
        return row

    def consume(self, raw):
        for i in range(0, len(raw)-self.chunk+1, self.chunk):
            self.update(raw[i:i+self.chunk])
        return StartSelector(self.rows, self.events, self.fs)


class StartSelector:
    def __init__(self, rows, events, fs=2_000_000):
        self.rows, self.events, self.fs = rows, events, fs
        self.row_times = [r['available_sample'] for r in rows]
        self.event_times = [e['time_s'] for e in events]

    def select(self, nominal_start, duration_samples, decimation):
        nominal_start = int(nominal_start)
        anchor = nominal_start + int(duration_samples)
        if nominal_start % decimation or duration_samples % decimation:
            raise ValueError('Nominal window must be on the existing sample grid')
        result = dict(nominal_start_sample=nominal_start, decision_sample=anchor,
                      start_sample=nominal_start, stop_sample_exclusive=anchor,
                      alignment='nominal_fallback', fallback_reason='no_usable_phase',
                      offset_samples=0, decimation=decimation)
        ri = bisect_right(self.row_times, anchor)-1
        if ri < 0 or not self.rows[ri]['phase_usable']:
            return result
        row = self.rows[ri]
        # Search only boundaries at/before the nominal start, known by decision.
        ei = bisect_right(self.event_times, nominal_start/self.fs)-1
        if ei < 0:
            result['fallback_reason'] = 'no_past_boundary'
            return result
        event = self.events[ei]
        if (event['available_sample'] > anchor or event['segment'] != row['reference_segment']
                or event['epoch'] != row['reference_epoch']):
            result['fallback_reason'] = 'segment_or_availability'
            return result
        if nominal_start/self.fs - event['time_s'] > 1/45:
            result['fallback_reason'] = 'stale_boundary'
            return result
        start = min(nominal_start//decimation,
                    int(np.floor(event['time_s']*self.fs/decimation + .5))) * decimation
        if start < 0:
            result['fallback_reason'] = 'record_boundary'
            return result
        result.update(start_sample=start, stop_sample_exclusive=start+duration_samples,
                      alignment='rcr_start', fallback_reason=None,
                      offset_samples=start-nominal_start, rcr_boundary_seconds=event['time_s'],
                      phase_available_sample=event['available_sample'],
                      segment=event['segment'], epoch=event['epoch'],
                      quantization_error_samples=start-event['time_s']*self.fs)
        assert result['stop_sample_exclusive'] <= anchor
        return result


def label_for_support(record, start, duration, guard):
    """Audit labels after label-blind start selection; invalid support is dropped."""
    stop = start + duration
    if start < 0 or stop > record['samples']:
        return None
    if start >= record['onset_sample'] + guard and stop <= record['end_sample'] - guard:
        return 1
    if stop <= record['onset_sample'] - guard or start >= record['end_sample'] + guard:
        return 0
    return None
