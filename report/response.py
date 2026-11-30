from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as r:
        for chunk in iter(lambda : r.read(4 * 1024 ** 2), b''):
            h.update(chunk)
    return h.hexdigest()

def yes(x):
    return str(x).lower() in ('true', '1', 'yes')

def hzlist(a):
    return '|'.join((format(x, '.10g') for x in a))

def get(name, root, out):
    n = int(name[3:5])
    ab = name.endswith('_AB')
    res = root / ('results' if n == 11 else 'set12/results')
    d = res if ab else root / 'comparisons/su-mu' / f'set{n}'
    out = out / name
    out.mkdir(parents=True, exist_ok=True)
    source = res / '09_frequency_response' if ab else d / ('09_frequency_mua_' + name.split('_')[-1])
    files = {
        'curves': source / 'frequency_responses.csv' if ab or name.endswith('_B') else d / ('frequency_responses.csv.gz' if n == 11 else 'frequency_responses.csv'),
        'tests': source / 'frequency_summary.csv' if ab else d / ('frequency_summary_mua_' + name.split('_')[-1] + '.csv'),
        'stimulus': res / '09_frequency_response/stimulus_audit.json',
        'trials': res / '08_sound_response/sound_trials.csv',
        'spikes': res / 'main_selection/main_spikes.csv' if ab else d / ('main_spikes.csv.gz' if n == 11 else 'main_spikes.csv')
    }
    freq = pd.read_csv(files['curves'], float_precision='round_trip')
    unit = pd.read_csv(files['tests'], float_precision='round_trip').set_index('unit_id', verify_integrity=True)
    event = pd.read_csv(files['spikes'], usecols=['unit_id', 'event_id', 'sample_index'])
    event = event.loc[event.unit_id.isin(unit.index)]
    trial = pd.read_csv(files['trials'], float_precision='round_trip').sort_values(['repetition', 'frequency_hz'])
    audit = json.loads(files['stimulus'].read_text())
    fs = audit['fs_hz']
    w = round(0.2 * fs)
    assert (audit['trials'], audit['ttl_rising_edges'], fs) == (410, 410, 30000)
    assert event.event_id.is_unique and set(event.unit_id) == set(unit.index) == set(freq.unit_id)
    assert len(freq) == 41 * len(unit) and (not freq.duplicated(['unit_id', 'frequency_hz']).any()) and freq.trials_presented.eq(10).all()
    assert trial.duration_ms.eq(200).all() and trial.onset_sample.is_unique and (len(trial) == 410)
    freq_hz = np.sort(trial.frequency_hz.unique())
    nr = 10
    nf = 41
    assert trial.repetition.nunique() == nr and len(freq_hz) == nf and np.array_equal(trial.frequency_hz.to_numpy().reshape(nr, nf), np.tile(freq_hz, (nr, 1)))
    starts = trial.onset_sample.to_numpy(dtype='int64')
    assert np.all(np.diff(np.sort(starts)) >= 2 * w)
    assert unit.q_frequency.between(0, 1).all() and (unit.frequency_effect.map(yes) == (unit.q_frequency < 0.05)).all()
    table = event.groupby('unit_id')
    source_f = freq.groupby('unit_id')
    draws = np.random.default_rng(11).integers(0, nr, size=(10000, nr))
    weights = np.column_stack([(draws == j).sum(axis=1) for j in range(nr)]).astype(float)
    inputs = {k: dict(path=str(p.relative_to(root)), sha256=sha(p)) for (k, p) in files.items()}
    matched = set(pd.read_csv(res / 'independent_sorting/matches.csv').unit_id) if ab else set()
    rows = []
    fds = []
    countrows = []
    for (uid, v) in unit.iterrows():
        rec = source_f.get_group(uid).sort_values('frequency_hz')
        assert np.array_equal(rec.frequency_hz, freq_hz), uid
        times = np.sort(table.get_group(uid).sample_index.to_numpy(dtype='int64'))
        assert len(times) == v.recording_events
        (lo, zero, hi) = np.searchsorted(times, [starts - w, starts, starts + w], side='left')
        pre = (zero - lo).reshape(nr, nf)
        post = (hi - zero).reshape(nr, nf)
        assert np.array_equal(pre.sum(axis=0), rec.baseline_spikes) and np.array_equal(post.sum(axis=0), rec.tone_spikes), uid
        assert pre.sum() == v.baseline_spikes and post.sum() == v.tone_spikes and np.array_equal(post.sum(axis=0), rec.phase_spikes)
        assert np.allclose(rec.exposure_pre_s, 2.0) and np.allclose(rec.exposure_post_s, 2.0)
        countrows.append(pd.DataFrame(dict(
            unit_id=uid,
            repetition=trial.repetition.values,
            frequency_hz=trial.frequency_hz.values,
            pre_count=pre.ravel(),
            post_count=post.ravel()
        )))
        boot = (weights @ post / nr - (weights @ pre.sum(axis=1) / 410)[:, None]) / 0.2
        ci = np.quantile(boot.max(axis=1), [0.025, 0.975])
        curve_ci = np.quantile(boot, [0.025, 0.975], axis=0) if len(unit) == 1 else None
        base = pre.mean()
        sd = pre.std(ddof=1)
        se = sd / np.sqrt(nr)
        md = post.mean(axis=0) - base
        net = md / 0.2
        total = int(pre.sum())
        diff = 41 * post.sum(axis=0) - total
        variance_numer = 410 * int(np.square(pre).sum()) - total * total
        responsive = (diff > 0) & (10 * 409 * diff ** 2 > 4 * 410 * variance_numer)
        np.testing.assert_array_equal(responsive, np.where(np.isclose(md, 2 * se, rtol=0, atol=1e-14), False, md > 2 * se))
        bf = freq_hz[diff == diff.max()]
        rf = freq_hz[responsive]
        amp = net.max()
        vs = rec.phase_vs_200ms.to_numpy(float)
        ray = rec.rayleigh_2nvs2.to_numpy(float)
        nsp = rec.phase_spikes.to_numpy()
        valid = nsp > 0
        assert np.array_equal(np.isfinite(vs), valid) and np.array_equal(np.isfinite(ray), valid)
        np.testing.assert_allclose(ray[valid], 2 * nsp[valid] * vs[valid] ** 2, rtol=1e-12, atol=1e-12)
        ph = (vs > 0.1) & (ray > 13.8) & valid
        assert np.array_equal(ph, rec.vs_gt_0p1_and_rayleigh_gt_13p8.map(yes))
        assert bool(ph.any()) == yes(v.vs_gt_0p1_and_rayleigh_gt_13p8)
        vi = np.flatnonzero(valid & np.isclose(vs, np.nanmax(vs), atol=1e-12, rtol=0)) if valid.any() else np.array([], int)
        idx = vi[0] if len(vi) else None
        row = dict(
            unit_id=uid,
            recording_spikes=len(times),
            best_frequency_hz=bf[0] if len(bf) == 1 else np.nan,
            best_frequency_count=len(bf),
            best_frequencies_hz=hzlist(bf),
            q_frequency=v.q_frequency,
            tuned=bool(v.q_frequency < 0.05),
            response_amplitude_spikes_s=amp,
            amplitude_ci95_low=ci[0],
            amplitude_ci95_high=ci[1],
            responsive_frequency_count=len(rf),
            responsive_low_hz=rf[0] if len(rf) else np.nan,
            responsive_high_hz=rf[-1] if len(rf) else np.nan,
            span_octaves=np.log2(rf[-1] / rf[0]) if len(rf) else np.nan,
            span_status='defined' if len(rf) else 'undefined',
            max_vs=float(np.clip(np.nanmax(vs), 0, 1)) if len(vi) else np.nan,
            max_vs_frequency_hz=freq_hz[idx] if idx is not None else np.nan,
            rayleigh_at_max_vs=ray[idx] if idx is not None else np.nan,
            phase_pass_at_max_vs=bool(ph[idx]) if idx is not None else pd.NA,
            phase_pass_any_frequency=bool(ph.any()) if valid.any() else pd.NA,
            phase_frequencies_testable=int(valid.sum()),
            max_vs_tied_frequencies_hz=hzlist(freq_hz[vi]),
            max_vs_tied_rayleigh='|'.join((format(ray[k], '.12g') for k in vi)),
            in_A=uid in matched if ab else pd.NA,
            in_B=float(v.amplitude_ratio) >= 2 if ab else yes(v.in_mua_B),
            baseline_mean_spikes_per_trial=base,
            baseline_sd_spikes_per_trial=sd,
            SE10_spikes_per_trial=se,
            sound_level_threshold_db_spl=np.nan
        )
        rows.append(row)
        fd = pd.DataFrame(dict(
            unit_id=uid,
            frequency_hz=freq_hz,
            trials=nr,
            pre_spikes=pre.sum(axis=0),
            tone_spikes=post.sum(axis=0),
            tone_mean_spikes_per_trial=post.mean(axis=0),
            common_baseline_spikes_per_trial=base,
            net_spikes_s=net,
            is_observed_peak=diff == diff.max(),
            is_responsive=responsive,
            vs=vs,
            rayleigh_2nvs2=ray,
            phase_spikes=nsp,
            phase_pass=pd.array([bool(x) if ok else pd.NA for (x, ok) in zip(ph, valid)], dtype='boolean')
        ))
        if curve_ci is not None:
            (fd['curve_ci95_low'], fd['curve_ci95_high']) = curve_ci
        fds.append(fd)
    frame = pd.DataFrame(rows)
    details = pd.concat(fds, ignore_index=True)
    frame.to_csv(out / f'{name}_response_properties.csv', index=False)
    details.to_csv(out / f'{name}_by_frequency.csv', index=False)
    pd.concat(countrows, ignore_index=True).to_csv(
        out / f'{name}_trial_counts.csv.gz',
        index=False,
        compression={'method': 'gzip', 'mtime': 0}
    )
    (out / f'{name}_inputs.json').write_text(json.dumps(dict(
        inputs=inputs,
        trial_cell_checks=2 * nr // nr * nf * len(frame),
        rounds=nr,
        window_samples=w,
        frequency_count=nf,
        bootstrap_seed=11,
        n_bootstrap=10000
    ), indent=2) + '\n')
    return (frame, details)
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    for name in ['set11_AB', 'set11_MUA_B', 'set11_MUA_all', 'set12_AB', 'set12_MUA_B', 'set12_MUA_all']:
        get(name, a.archive, a.out)
