from pathlib import Path
from contextlib import contextmanager
import argparse
import csv
import hashlib
import json
import time
import numpy as np
import pandas as pd
import spikeinterface.full as si
from importlib.metadata import version
from shared import todict, cover, band
RUNS = ['local', 'nov02', 'default', 'nofilter']
CAPS = [30, 8, 5]
ccols = [f'contact_{i}' for i in range(6)]

def configure(run, out, trial, cap8, cap5):
    global R, C, O, OLD, D, TRIAL
    (R, C, TRIAL) = (run, out, trial)
    O = R / 'SI_RUN'
    OLD = O / 'comparison'
    D = {30: R, 8: cap8, 5: cap5}
    C.mkdir(parents=True, exist_ok=True)

@contextmanager
def step(name):
    t = time.monotonic()
    state = 'ok'
    try:
        yield
    except BaseException:
        state = 'error'
        raise
    finally:
        with (C / 'timings.csv').open('a') as f:
            csv.writer(f).writerow([name, round(time.monotonic() - t, 4), state])
        print(name, state, flush=True)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(k, name, **kw):
    return pd.read_csv(D[k] / 'results' / name, **kw)

def msload():
    objs = {'local': si.load(O / 'mountainsort5/full/sorting')}
    for name in RUNS[1:]:
        spikes = pd.read_csv(O / 'from_jax' / f'spikes_{name}.csv')
        objs[name] = si.NumpySorting.from_unit_dict(todict(spikes, 'unit_id'), 30000)
    return objs

def save(rows, name):
    pd.DataFrame(rows).to_csv(C / name, index=False)

def compute():
    with (C / 'timings.csv').open('x') as f:
        csv.writer(f).writerow(['step', 'seconds', 'status'])
    main = {}
    groups = {}
    manifest = []
    with step('validate_inputs_and_shared_event_ids'):
        settings = json.loads((OLD / 'settings.json').read_text())
        assert version('spikeinterface') == settings['local_SI'] and version('mountainsort5') == settings['local_MS5']
        for v in pd.read_csv(OLD / 'verified_files.csv').itertuples():
            assert sha(O / 'from_jax' / v.file) == v.sha256, v.file
        objs = msload()
        ms = {tag: {u: ob.get_unit_spike_train(u) for u in ob.unit_ids} for (tag, ob) in objs.items()}
        assert [len(ms[t]) for t in RUNS] == [35, 48, 44, 49]
        assert [sum(map(len, ms[t].values())) for t in RUNS] == [29761, 33576, 40934, 37173]
        oldp = pd.read_csv(OLD / 'pairwise_summary.csv')
        for cohort in ('R60_411', 'R60_407'):
            hist = oldp[oldp.cohort == cohort].set_index('run').loc[RUNS]
            assert hist.matches.tolist() == [4, 5, 5, 5] and hist.ms5_units.tolist() == [35, 48, 44, 49]
            assert hist.r60_units.eq(int(cohort[-3:])).all()
        verified = json.loads((O / 'recording/verified.json').read_text())
        trial = pd.read_csv(TRIAL)
        assert trial.trial_unit_id.nunique() == 407 and trial.event_id.is_unique and (len(trial) == 91148)
        expected = pd.read_csv(R / 'DIAG/diag3_cap_sensitivity.csv').set_index('cap')
        rec0 = read(30, '01_input_check/recording_summary.csv')
        geom0 = read(30, '01_input_check/channels.csv')
        info = rec0.iloc[0]
        assert info.sample_rate_hz == verified['frequency'] == 30000 and info.first_hardware_timestamp == verified['offset_sample'] == 14728192
        assert info.valid_samples == verified['samples'] == 10097664 and (not info.gaps_in_valid_recording) and (not info.overlaps_in_valid_recording)
        np.testing.assert_array_equal(geom0.loc[geom0['include'], 'channel'], verified['channel_ids'])
        wf0 = None
        pre = None
        for k in CAPS:
            p = D[k] / 'results'
            rec = read(k, '01_input_check/recording_summary.csv')
            pd.testing.assert_frame_equal(rec0, rec)
            geom = read(k, '01_input_check/channels.csv')
            pd.testing.assert_frame_equal(geom0, geom)
            wf = read(
                k,
                '05_waveforms/waveform_events.csv',
                usecols=['event_id', 'channel', 'sample_index', 'time_seconds', *ccols]
            )
            assert wf.event_id.is_unique and np.isin(wf[ccols], verified['channel_ids']).all()
            wf['waveform_row'] = np.arange(len(wf))
            if wf0 is None:
                wf0 = wf
            else:
                pd.testing.assert_frame_equal(wf, wf0)
            sig = sha(p / '06_sorting/cluster_assignments.csv')
            cache = sha(p / '05_waveforms/waveforms.npy')
            if k == 30:
                cache0 = cache
            assert cache == cache0 and sig == expected.loc[k, 'sorting_signature']
            a = read(k, '06_sorting/cluster_assignments.csv')
            a = wf[['event_id', 'channel']].merge(a, on=['event_id', 'channel'], validate='one_to_one')
            assert len(a) == len(wf) == 251607 and np.array_equal(a.event_id, wf.event_id)
            q = read(k, '07_quality/group_metrics.csv')
            assert q.sorting_signature.eq(sig).all()
            groups[k] = q.set_index(['channel', 'cluster'], verify_integrity=True)
            actual = a.groupby(['channel', 'cluster']).size().sort_index()
            pd.testing.assert_series_equal(actual, groups[k].events.sort_index(), check_names=False)
            a['uid'] = ['CH%02d_C%d' % (x, y) for (x, y) in zip(a.channel, a.cluster)]
            a['label'] = q.set_index(['channel', 'cluster']).quality_label.reindex(pd.MultiIndex.from_frame(a[['channel', 'cluster']])).to_numpy()
            sub = read(k, 'main_selection/main_spikes.csv')
            main[k] = sub
            u = read(k, 'main_selection/main_units.csv')
            assert sub.event_id.is_unique and (sub.quality_label == 'single_unit').all()
            assert len(sub) == {30: 91516, 8: 99357, 5: 98304}[k] and sub.unit_id.nunique() == {30: 411, 8: 148, 5: 96}[k]
            pd.testing.assert_series_equal(
                sub.groupby('unit_id').size().sort_index(),
                u.set_index('unit_id', verify_integrity=True).events_after_dedup.sort_index(),
                check_names=False
            )
            points = wf.set_index('event_id').loc[sub.event_id]
            for f in ['sample_index', 'channel', 'waveform_row']:
                np.testing.assert_array_equal(sub[f], points[f])
            np.testing.assert_allclose(sub.time_seconds * 30000, sub.sample_index, rtol=0, atol=1e-06)
            np.testing.assert_array_equal(a.set_index('event_id').loc[sub.event_id, 'uid'], sub.unit_id)
            if pre is None:
                pre = wf.copy()
            pre[f'u{k}'] = a.uid.values
            pre[f'label{k}'] = a.label.values
            pre[f'main{k}'] = pre.event_id.isin(sub.event_id)
            manifest.append(dict(
                cap=k,
                root=str(D[k]),
                main_units=len(u),
                main_spikes=len(sub),
                pre_units=len(q),
                pre_events=len(wf),
                sample_rate=info.sample_rate_hz,
                samples=info.valid_samples,
                first_hardware_sample=info.first_hardware_timestamp,
                connected=info.connected_channels,
                cluster_assignment_sha256=sig,
                waveform_sha256=cache,
                main_spikes_sha256=sha(p / 'main_selection/main_spikes.csv')
            ))
        tr = main[30].set_index('event_id').loc[trial.event_id]
        for col in ('sample_index', 'waveform_row', 'unit_id'):
            np.testing.assert_array_equal(tr[col], trial[col])
        save(manifest, 'verified_inputs.csv')
        pre.to_csv(C / 'event_lineage.csv.gz', index=False)
    with step('pre_dedup_flows'):
        flows = []
        for k in [8, 5]:
            g = pre.groupby(['u30', 'label30', f'u{k}', f'label{k}']).agg(
                shared_event_ids=('event_id', 'size'),
                old_main_events=('main30', 'sum'),
                new_main_events=(f'main{k}', 'sum')
            ).reset_index()
            g.columns = [
                'old_unit',
                'old_label',
                'new_unit',
                'new_label',
                'shared_event_ids',
                'old_main_events',
                'new_main_events'
            ]
            g['cap'] = k
            g['old_total'] = g.groupby('old_unit').shared_event_ids.transform('sum')
            g['new_total'] = g.groupby('new_unit').shared_event_ids.transform('sum')
            g['fraction_of_old'] = g.shared_event_ids / g.old_total
            g['fraction_of_new'] = g.shared_event_ids / g.new_total
            both = pre.loc[pre.main30 & pre[f'main{k}']].groupby(['u30', f'u{k}']).size()
            g['main_in_both'] = both.reindex(pd.MultiIndex.from_frame(g[['old_unit', 'new_unit']]), fill_value=0).values
            assert g.shared_event_ids.sum() == len(pre) and g.new_main_events.sum() == len(main[k])
            flows.append(g)
        pd.concat(flows).to_csv(C / 'event_flow_pre13.csv', index=False)
    allpair = []
    summ = []
    dist = []
    forw = []
    rev = []
    frows = []
    fsum = []
    revsum = []
    ampall = []
    amp = {}
    bins = ['<1.5', '[1.5,2)', '[2,3)', '>=3']
    for k in [8, 5]:
        sub = main[k]
        trains = todict(sub, 'unit_id')
        sort = si.NumpySorting.from_unit_dict(trains, 30000)
        c = f'cap{k}'
        with step(c + '_amplitude_inputs'):
            metricfile = D[k] / 'bombcell/full/metrics.csv'
            mapfile = metricfile.with_name('unit_channel_map.csv')
            if metricfile.is_file() and mapfile.is_file():
                m = pd.read_csv(metricfile)[['unit_id', 'amplitude_median']].merge(
                    pd.read_csv(mapfile)[['unit_id', 'channel', 'cluster']],
                    on='unit_id',
                    validate='one_to_one'
                )
                m = read(k, 'main_selection/main_units.csv').merge(
                    m,
                    on=['channel', 'cluster'],
                    how='left',
                    validate='one_to_one',
                    suffixes=('', '_bc')
                ).merge(read(k, '03_peak_detection/thresholds.csv')[['channel', 'threshold_uv']], on='channel', validate='many_to_one')
                m['ratio'] = m.amplitude_median.abs() / m.threshold_uv
                m['ratio_bin'] = pd.cut(m.ratio, [-np.inf, 1.5, 2, 3, np.inf], right=False, labels=bins).astype('object').fillna('missing')
            else:
                m = read(k, 'main_selection/main_units.csv')
                m['ratio_bin'] = 'missing'
                m['ratio'] = np.nan
            m['cap'] = k
            amp[k] = m
        rx = {u: np.zeros(len(b), dtype=bool) for (u, b) in trains.items()}
        matched = set()
        for tag in RUNS:
            with step(c + '_pair_and_coverage_' + tag):
                cp = si.compare_two_sorters(
                    sort,
                    objs[tag],
                    sorting1_name=c,
                    sorting2_name=tag,
                    delta_time=0.4,
                    match_score=0.5
                )
                assert cp.delta_frames == 12
                mat = cp.agreement_scores.rename_axis(index='r60_unit_id', columns='ms5_unit_id')
                f = mat.stack().rename('score').to_frame()
                f['coincident_spikes_si'] = cp.match_event_count.stack()
                f = f.reset_index()
                f['hungarian_match'] = f.r60_unit_id.map(cp.hungarian_match_12) == f.ms5_unit_id
                f['r60_spikes'] = f.r60_unit_id.map({u: len(b) for (u, b) in trains.items()})
                f['ms5_spikes'] = f.ms5_unit_id.map({u: len(b) for (u, b) in ms[tag].items()})
                f['run'] = tag
                f['cohort'] = c
                h = f[f.hungarian_match]
                assert h.ms5_unit_id.is_unique and h.r60_unit_id.is_unique and (h.score >= 0.5).all()
                matched.update(h.r60_unit_id)
                allpair.append(f)
                summ.append(dict(
                    run=tag,
                    cohort=c,
                    ms5_units=len(ms[tag]),
                    r60_units=len(trains),
                    ms5_spikes=sum(map(len, ms[tag].values())),
                    r60_spikes=len(sub),
                    matches=len(h),
                    fraction_ms5=len(h) / len(ms[tag]),
                    fraction_r60=len(h) / len(trains),
                    possible_pairs=len(f),
                    pairs_score_ge_05=int((f.score >= 0.5).sum())
                ))
                for (typ, v) in [
                    ('all', f.score),
                    ('matched', h.score),
                    ('best_per_ms5', mat.max(axis=0)),
                    ('best_per_r60', mat.max(axis=1))
                ]:
                    dist.append(dict(
                        run=tag,
                        cohort=c,
                        population=typ,
                        n=len(v),
                        **dict(zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'], v.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).values))
                    ))
                subset = []
                for (u, a) in ms[tag].items():
                    nums = []
                    for (r, b) in trains.items():
                        hits = int(cover(a, b).sum())
                        nums.append(hits)
                        if hits:
                            forw.append(dict(
                                cap=k,
                                run=tag,
                                ms5_unit_id=u,
                                gmm_unit=r,
                                ms5_spikes=len(a),
                                covered=hits,
                                fraction=hits / len(a)
                            ))
                    row = dict(
                        cap=k,
                        run=tag,
                        ms5_unit_id=u,
                        ms5_spikes=len(a),
                        **{f'n_ge_{p}pct': sum((100 * v >= p * len(a) for v in nums)) for p in (5, 10, 20)}
                    )
                    subset.append(row)
                    frows.append(row)
                for pct in (5, 10, 20):
                    vs = [q[f'n_ge_{pct}pct'] for q in subset]
                    fsum.append(dict(
                        cap=k,
                        run=tag,
                        pct=pct,
                        minimum=min(vs),
                        median=np.median(vs),
                        maximum=max(vs)
                    ))
                union = np.unique(np.concatenate(list(ms[tag].values())))
                for (r, b) in trains.items():
                    mask = cover(b, union)
                    num = int(mask.sum())
                    rx[r] |= mask
                    rev.append(dict(
                        cohort=c,
                        run=tag,
                        r60_unit_id=r,
                        spikes=len(b),
                        covered=num,
                        fraction=num / len(b),
                        fraction_bin=band(num, len(b))
                    ))
        for (r, mask) in rx.items():
            num = int(mask.sum())
            rev.append(dict(
                cohort=c,
                run='any_of_four',
                r60_unit_id=r,
                spikes=len(mask),
                covered=num,
                fraction=num / len(mask),
                fraction_bin=band(num, len(mask))
            ))
        tmp = pd.DataFrame([v for v in rev if v['cohort'] == c])
        m = amp[k]
        m['matched_once'] = m.unit_id.isin(matched)
        m['zero_all_four'] = m.unit_id.map(tmp[tmp.run == 'any_of_four'].set_index('r60_unit_id').covered) == 0
        for z in [*bins, 'missing']:
            mm = m[m.ratio_bin == z]
            ids = set(mm.unit_id)
            a = dict(
                cohort=c,
                ratio_bin=z,
                units=len(mm),
                hungarian_at_least_once=int(mm.matched_once.sum()),
                zero_in_all_four=int(mm.zero_all_four.sum())
            )
            for tag in RUNS:
                a['zero_' + tag] = int(((tmp.run == tag) & tmp.r60_unit_id.isin(ids) & (tmp.covered == 0)).sum())
            a['zero_in_at_least_one_run'] = tmp[(tmp.run != 'any_of_four') & tmp.r60_unit_id.isin(ids) & (tmp.covered == 0)].r60_unit_id.nunique()
            ampall.append(a)
    with step('save_and_check_tables'):

        def combined(name, df):
            prev = pd.read_csv(OLD / (name + '.csv'))
            prev['source'] = 'previous'
            df['source'] = 'new'
            return pd.concat([prev, df], ignore_index=True)
        p = combined('pairwise_scores', pd.concat(allpair, ignore_index=True))
        p.to_csv(C / 'pairwise_scores.csv', index=False)
        p[p.hungarian_match].to_csv(C / 'pairwise_matches.csv', index=False)
        s = combined('pairwise_summary', pd.DataFrame(summ))
        assert len(s) == 16 and s.possible_pairs.sum() == len(p) and (s.matches.sum() == p.hungarian_match.sum())
        s.to_csv(C / 'pairwise_summary.csv', index=False)
        combined('score_distributions', pd.DataFrame(dist)).to_csv(C / 'score_distributions.csv', index=False)
        combined('amplitude_bin_summary', pd.DataFrame(ampall)).to_csv(C / 'amplitude_bin_summary.csv', index=False)
        pd.concat(list(amp.values())).to_csv(C / 'amplitude_by_unit.csv', index=False)
        save(forw, 'forward_nonzero_pairs.csv')
        save(frows, 'forward_per_ms5.csv')
        save(fsum, 'forward_distribution.csv')
        save(rev, 'reverse_per_gmm.csv')
        for ((c, tag), x) in pd.DataFrame(rev).groupby(['cohort', 'run']):
            counts = x.fraction_bin.value_counts()
            revsum.append(dict(
                cohort=c,
                run=tag,
                units=len(x),
                **{z: int(counts.get(z, 0)) for z in ('0', '(0,10%)', '[10%,50%)', '>=50%')}
            ))
        combined('reverse_coverage_distribution', pd.DataFrame(revsum)).to_csv(C / 'reverse_distribution.csv', index=False)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--trial-events', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cap8', type=Path, required=True)
    p.add_argument('--cap5', type=Path, required=True)
    a = p.parse_args()
    configure(a.run, a.out, a.trial_events, a.cap8, a.cap5)
    compute()
