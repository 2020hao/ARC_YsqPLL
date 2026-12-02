"""Bind human export labels to an existing, explicit recording membership."""
from pathlib import Path
from ..io import read, rows, sha, write_rows

EXCLUDED = {'微波炉', '台灯', '电视'}

def convert_bounds(export):
    # points/end_points are seconds in the original coordinate system.
    # manual_offsets[0] is in samples. source_sample_offsets is NOT subtracted again.
    onset = round(export['points']['114'] * 2_000_000) - export['manual_offsets'][0]
    end = round(export['end_points']['114'] * 2_000_000) - export['manual_offsets'][0]
    if not 0 <= onset < end <= export['samples']:
        raise ValueError('Converted labels fall outside exported recording')
    return onset, end

def build(membership, exports, bin_root, output):
    if Path(output).exists():
        raise FileExistsError(output)
    result = []
    for member in rows(membership):
        if member['target'] in EXCLUDED:
            raise ValueError('Excluded target in membership')
        p = Path(exports) / (member['record_id'] + '.json')
        export = read(p)
        outputs = [v for v in export['outputs'] if '/NET9770_114/' in v['path'].replace('\\', '/')]
        if len(outputs) != 1:
            raise ValueError('Expected exactly one NET9770_114 export')
        selected = outputs[0]
        relative = selected['path'].replace('\\', '/').split('/人工对齐_BIN/', 1)[1]
        path = (Path(bin_root) / relative).resolve()
        if not path.is_relative_to(Path(bin_root).resolve()):
            raise ValueError('Export path escapes BIN root')
        onset, end = convert_bounds(export)
        if path.stat().st_size != selected['size']:
            raise ValueError('BIN size mismatch')
        result.append({**member, 'source_path': str(path), 'source_size': selected['size'],
            'source_header_sha256': selected['header'], 'samples': export['samples'],
            'sample_rate': 2_000_000, 'channel_index': 6,
            'channel_polarity_applied': export['channel_polarity']['114'][6],
            'onset_sample': onset, 'end_sample': end, 'export_json_sha256': sha(p),
            'source_record_original': export['source']})
    if len({r['record_id'] for r in result}) != len(result):
        raise ValueError('Duplicate recording')
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, result)
