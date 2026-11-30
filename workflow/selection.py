import hashlib
import json
from pathlib import Path
import pandas as pd
from make_numeric_review import main as make_numeric_review

def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()

def train_signature(events):
    keys = ['unit_id', 'event_id', 'sample_index']
    flat = events[keys].sort_values(keys).to_csv(index=False)
    return hashlib.sha256(flat.encode()).hexdigest()

def numeric_review(results, output, signature):
    qc = results / 'numeric_qc'
    identity = json.loads((qc / 'input_identity.json').read_text())
    if signature != identity['sorting_signature'] or fingerprint(qc / 'metrics.csv') != identity['metrics_sha256'] or fingerprint(results / '05_waveforms/waveform_events.csv') != identity['waveform_event_table_sha256'] or (fingerprint(results / '05_waveforms/waveforms.npy') != identity['qc_source_waveforms_sha256']):
        raise ValueError('Bombcell inputs changed. Run workflow/rebuild.py DATASET qc after cell 11.')
    output.parent.mkdir(parents=True, exist_ok=True)
    make_numeric_review(results / '07_quality/group_metrics.csv', qc / 'metrics.csv', output)

def select_units(results, units, spikes, minimum=34):
    candidates = units.loc[units.quality_label.eq('single_unit') & units.events_after_dedup.ge(minimum) & units.duplicate_flagged_events.eq(0)].copy()
    columns = [
        'unit_id',
        'channel',
        'cluster',
        'quality_label',
        'events_after_dedup',
        'duplicate_flagged_events'
    ]
    base = candidates[columns]
    events = spikes.loc[spikes.unit_id.isin(base.unit_id)].copy()
    assert events.event_id.is_unique and (not events.duplicate_review_flag.any())
    counts = events.groupby('unit_id').size().sort_index()
    pd.testing.assert_series_equal(
        counts,
        base.set_index('unit_id').events_after_dedup.sort_index(),
        check_names=False
    )
    (candidate_dir, primary_dir) = (results / 'candidate_selection', results / 'main_selection')
    for folder in (candidate_dir, primary_dir):
        folder.mkdir(exist_ok=True)
    base.to_csv(candidate_dir / 'main_units.csv', index=False)
    events.to_csv(candidate_dir / 'main_spikes.csv', index=False)
    independent = results / 'independent_sorting'
    manifest = json.loads((independent / 'input_identity.json').read_text())
    signature = fingerprint(results / '06_sorting/cluster_assignments.csv')
    if train_signature(events) != manifest['candidate_trains_sha256'] or signature != manifest['sorting_signature'] or fingerprint(independent / 'matches.csv') != manifest['matches_sha256'] or any((fingerprint(independent / name) != digest for (name, digest) in manifest['sorter_trains'].items())):
        raise ValueError('Candidate or reference trains changed. Run workflow/compare_sorters.py DATASET, then rerun cell 15.')
    matches = pd.read_csv(independent / 'matches.csv')
    assert matches.score.ge(0.5).all() and set(matches.unit_id) <= set(base.unit_id)
    qc = pd.read_csv(results / 'numeric_qc/metrics.csv', float_precision='round_trip')
    thresholds = pd.read_csv(results / '03_peak_detection/thresholds.csv', float_precision='round_trip')
    scored = base.merge(
        qc[['channel', 'cluster', 'amplitude_median']],
        on=['channel', 'cluster'],
        how='left',
        validate='one_to_one'
    )
    scored = scored.merge(
        thresholds[['channel', 'threshold_uv']],
        on='channel',
        how='left',
        validate='many_to_one'
    )
    assert scored.amplitude_median.notna().all() and scored.threshold_uv.gt(0).all()
    scores = scored.amplitude_median.abs() / scored.threshold_uv
    flags = pd.DataFrame(dict(
        unit_id=scored.unit_id,
        amplitude_ratio=scores,
        in_A=scored.unit_id.isin(matches.unit_id),
        in_B=scores.ge(2)
    ))
    keep = flags.loc[flags.in_A | flags.in_B, 'unit_id']
    flags[['in_A', 'in_B']] = flags[['in_A', 'in_B']].replace({True: 'yes', False: 'no'})

    def attach(frame):
        return frame.drop(columns=['in_A', 'in_B', 'amplitude_ratio'], errors='ignore').merge(flags, on='unit_id', validate='many_to_one')
    for (folder, group_ids) in [(candidate_dir, base.unit_id), (primary_dir, keep)]:
        flags.loc[flags.unit_id.isin(group_ids)].to_csv(folder / 'tier_units.csv', index=False)
        attach(base.loc[base.unit_id.isin(group_ids)]).to_csv(folder / 'main_units.csv', index=False)
        selected_events = attach(events.loc[events.unit_id.isin(group_ids)])
        selected_events['single_unit_analysis'] = True
        selected_events.to_csv(folder / 'main_spikes.csv', index=False)
    return (flags, set(keep))
