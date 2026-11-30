import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from selection import fingerprint

def replay_reader(root, dataset, temp):
    notebook = json.loads((root / f'set{dataset}_analysis.ipynb').read_text())
    state = {'__name__': '__main__'}
    os.chdir(root)
    for i in range(4):
        exec(compile(''.join(notebook['cells'][i]['source']), f'cell_{i + 1}', 'exec'), state)
        if i == 0:
            for (var, sub) in [
                ('RESULTS_DIR', ''),
                ('INPUT_RESULTS', '01_input_check'),
                ('FILTER_RESULTS', '02_preprocessing')
            ]:
                state[var] = temp / 'reader' / sub
                state[var].mkdir(exist_ok=True, parents=True)
    return state

def save_binary(state, results, temp, filtered):
    params = pd.read_csv(results / 'parameters.csv').set_index('parameter')
    n = int(state['valid_samples'])
    fs = float(state['sample_rate'])
    chunk = round(float(params.loc['processing_chunk', 'value']) * fs)
    padding = int(state['padding_samples']) if filtered else 0
    path = temp / 'recording.f32'
    with path.open('wb') as stream:
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            lo = max(0, start - padding)
            hi = min(n, stop + padding)
            voltage = state['read_voltage'](lo, hi)
            if filtered:
                voltage = state['preprocess'](voltage)[1]
            np.ascontiguousarray(voltage[:, start - lo:stop - lo].T, dtype='float32').tofile(stream)
    return path

def qc(state, results, temp):
    import bombcell
    from threadpoolctl import threadpool_limits
    from qc_adapter import build_analyzer, verify_waveforms
    binary = save_binary(state, results, temp, True)
    output = results / 'numeric_qc'
    output.mkdir(exist_ok=True)
    config = Path(__file__).resolve().parent / 'config'
    params = json.loads((config / 'qc_params.json').read_text())
    thresholds = json.loads((config / 'thresholds_used.json').read_text())
    waves_dir = results / '05_waveforms'
    events = pd.read_csv(waves_dir / 'waveform_events.csv')
    events['waveform_row'] = np.arange(len(events))
    assignment = results / '06_sorting/cluster_assignments.csv'
    events = events.merge(
        pd.read_csv(assignment),
        on=['event_id', 'channel'],
        validate='one_to_one'
    ).dropna(subset=['cluster'])
    events['cluster'] = events.cluster.astype(int)
    events['unit_id'] = 'CH' + events.channel.astype(str) + '_C' + events.cluster.astype(str)
    analyzer = build_analyzer(
        events,
        state['channels'],
        temp / 'analyzer',
        state['sample_rate'],
        state['valid_samples'],
        binary
    )
    jobs = dict(n_jobs=1, chunk_duration='1s', progress_bar=False)
    with threadpool_limits(limits=1):
        analyzer.compute('random_spikes', method='all', seed=20261118)
        analyzer.compute('noise_levels', random_slices_kwargs={'seed': 20261118}, **jobs)
        analyzer.compute('waveforms', ms_before=1.0, ms_after=61 / 30, **jobs)
        verify_waveforms(analyzer, events, np.load(waves_dir / 'waveforms.npy', mmap_mode='r'), temp)
        analyzer.compute('templates', operators=['average'])
        analyzer.compute('template_metrics', include_multi_channel_metrics=False)
        (_, metrics, _) = bombcell.run_bombcell_qc(
            analyzer,
            output_folder=temp / 'qc',
            params=params,
            thresholds=thresholds,
            n_jobs=1,
            progress_bar=False
        )
    metrics.to_csv(temp / 'metrics.csv', index_label='unit_id')
    metrics = pd.read_csv(temp / 'metrics.csv', float_precision='round_trip').merge(
        events[['unit_id', 'channel', 'cluster']].drop_duplicates(),
        on='unit_id',
        validate='one_to_one'
    )
    counts = events.groupby('unit_id').size().sort_index()
    pd.testing.assert_series_equal(
        counts,
        metrics.set_index('unit_id').num_spikes.sort_index(),
        check_names=False
    )
    target = output / 'metrics.csv'
    metrics.to_csv(target, index=False)
    identity = dict(
        sorting_signature=fingerprint(assignment),
        metrics_sha256=fingerprint(target),
        waveform_event_table_sha256=fingerprint(waves_dir / 'waveform_events.csv'),
        qc_source_waveforms_sha256=fingerprint(waves_dir / 'waveforms.npy')
    )
    (output / 'input_identity.json').write_text(json.dumps(identity, indent=2) + '\n')

def mountain(state, results, dataset, temp):
    import spikeinterface.full as si
    from probeinterface import Probe
    fs = float(state['sample_rate'])
    ids = state['active_channels']
    binary = save_binary(state, results, temp, False)
    raw = si.read_binary(
        file_paths=[binary],
        sampling_frequency=fs,
        num_channels=len(ids),
        channel_ids=ids.tolist(),
        dtype='float32',
        gain_to_uV=1.0,
        offset_to_uV=0.0
    )
    coords = state['channels'].set_index('channel').loc[ids, ['map_x', 'map_y']].to_numpy()
    probe = Probe(ndim=2, si_units='um')
    probe.set_contacts(positions=coords, shapes='circle', shape_params={'radius': 1})
    probe.set_contact_ids(ids.astype(str))
    probe.set_device_channel_indices(np.arange(len(ids)))
    raw.set_probe(probe)
    assert raw.get_num_samples() == state['valid_samples'] and raw.get_start_time() == 0
    probe_ids = ids[[0, len(ids) // 2, -1]]
    np.testing.assert_array_equal(raw.get_traces(start_frame=0, end_frame=1000, channel_ids=probe_ids), state['read_voltage'](0, 1000, probe_ids).T)
    rec = si.common_reference(si.bandpass_filter(
        raw,
        freq_min=300,
        freq_max=6000,
        filter_order=3,
        ftype='butter',
        filter_mode='sos',
        margin_ms=100
    ), operator='median', reference='global')
    folder = results / 'independent_sorting'
    folder.mkdir(exist_ok=True)
    tags = ['local'] if dataset == '11' else ['default', 'nofilter']
    for tag in tags:
        options = {'filter': False} if tag == 'nofilter' else {}
        sorting = si.run_sorter('mountainsort5', recording=rec, folder=temp / tag, **options)
        events = sorting.to_spike_vector()
        pd.DataFrame({'unit_id': sorting.unit_ids[events['unit_index']], 'sample_index': events['sample_index']}).to_csv(folder / f'spikes_{tag}.csv', index=False)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild quality metrics or independent sorting.')
    parser.add_argument('dataset', choices=['11', '12'])
    parser.add_argument('stage', choices=['qc', 'mountain'])
    parser.add_argument(
        '--scratch',
        type=Path,
        help='Local filesystem with space for calibrated voltage and analyzer cache.'
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.scratch) as work:
        temp = Path(work)
        state = replay_reader(root, args.dataset, temp)
        if args.stage == 'qc':
            qc(state, root / 'results' / f'set{args.dataset}', temp)
        else:
            mountain(state, root / 'results' / f'set{args.dataset}', args.dataset, temp)
