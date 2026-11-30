import numpy as np
import pandas as pd
import spikeinterface.full as si

def build_analyzer(events, channels, folder, fs, n, binary):
    active = channels.loc[channels.include, 'channel'].to_numpy()
    rec = si.BinaryRecordingExtractor(
        binary,
        sampling_frequency=fs,
        dtype='float32',
        num_channels=len(active),
        channel_ids=active,
        gain_to_uV=1.0,
        offset_to_uV=0.0,
        is_filtered=True
    )
    coords = channels.set_index('channel').loc[active, ['map_x', 'map_y']].to_numpy()
    rec.set_dummy_probe_from_locations(coords)
    rec.annotate(
        geometry_units_confirmed=False,
        geometry_units_note='unconfirmed B coordinates; physical metrics disabled',
        preprocessing='already B bandpass then CMR; do not filter/reference again'
    )
    trains = {u: g.sample_index.to_numpy(dtype=np.int64) for (u, g) in events.groupby('unit_id', sort=True)}
    sorting = si.NumpySorting.from_unit_dict(trains, sampling_frequency=fs)
    unitids = sorting.unit_ids
    info = events.groupby('unit_id', sort=True).first().loc[unitids]
    mask = np.zeros((len(unitids), len(active)), bool)
    for (i, r) in enumerate(info.itertuples()):
        mask[i, pd.Index(active).get_indexer([getattr(r, f'contact_{j}') for j in range(6)])] = True
    sparsity = si.ChannelSparsity(mask, unitids, active)
    main = pd.Index(active).get_indexer(info.channel)
    analyzer = si.create_sorting_analyzer(
        sorting,
        rec,
        format='binary_folder',
        folder=folder,
        sparsity=sparsity,
        main_channel_indices=main,
        return_in_uV=True,
        seed=20261118
    )
    assert analyzer.get_num_samples() == n
    assert np.array_equal(analyzer.channel_ids, active)
    assert len(analyzer.sorting.to_spike_vector()) == len(events)
    for (unit, g) in events.groupby('unit_id'):
        assert np.array_equal(analyzer.sorting.get_unit_spike_train(unit), g.sample_index)
    info[['channel', 'cluster', *[f'contact_{j}' for j in range(6)]]].to_csv(folder.parent / 'unit_channel_map.csv')
    return analyzer

def verify_waveforms(analyzer, events, waves, output):
    extension = analyzer.get_extension('waveforms')
    assert extension.nbefore == 30 and extension.nafter == 61
    rows = []
    for (unit, g) in events.groupby('unit_id', sort=True):
        extracted = extension.get_waveforms_one_unit(unit)
        assert len(extracted) == len(g) and extracted.shape[1:] == (91, 6)
        sparse_ids = analyzer.sparsity.unit_id_to_channel_ids[unit]
        contacts = g.iloc[0][[f'contact_{j}' for j in range(6)]].to_numpy()
        pos = pd.Index(sparse_ids).get_indexer(contacts)
        for k in np.unique(np.linspace(0, len(g) - 1, min(3, len(g)), dtype=int)):
            expected = waves[int(g.iloc[k].waveform_row)]
            actual = extracted[k][:, pos].T
            error = float(np.max(np.abs(actual - expected)))
            assert error < 0.0001, (unit, int(g.iloc[k].event_id), error)
            rows.append({'unit_id': unit, 'event_id': int(g.iloc[k].event_id), 'max_abs_error_uv': error})
    pd.DataFrame(rows).to_csv(output / 'si_waveform_validation.csv', index=False)
    return max((r['max_abs_error_uv'] for r in rows))
