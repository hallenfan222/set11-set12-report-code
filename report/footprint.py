from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import binom
import os
D = Path(os.environ['R60_RUN'])
O = Path(os.environ['FOOTPRINT_OUT'])
O.mkdir(parents=True, exist_ok=True)
R = D / 'results'
F = Path(os.environ['FOOTPRINT_INPUTS'])
CACHE = Path(os.environ['FOOTPRINT_CACHE'])
FS = 30000
OFF = np.arange(-30, 61)
C = [f'contact_{i}' for i in range(6)]

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def dist_to(a, b):
    if not len(b):
        return np.full(len(a), 2 ** 40, dtype='int64')
    j = np.searchsorted(b, a)
    return np.minimum(abs(a - b[np.maximum(0, j - 1)]), abs(a - b[np.minimum(j, len(b) - 1)]))

def independent(t, partner):
    idx = np.flatnonzero(dist_to(t, partner) > 90)
    if len(idx) > 1 and np.diff(t[idx]).min() <= 90:
        keep = []
        last = -1000
        for k in idx:
            if t[k] - last > 90:
                keep.append(k)
                last = t[k]
        idx = np.asarray(keep, dtype=int)
    return idx

def match(a, b):
    left = np.searchsorted(b, a - 15)
    right = np.searchsorted(b, a + 15, side='right')
    ia = []
    ib = []
    nextb = 0
    for i in np.flatnonzero(right > left):
        j = max(left[i], nextb)
        if j < right[i]:
            ia.append(i)
            ib.append(j)
            nextb = j + 1
    return (np.array(ia, int), np.array(ib, int))

def all_dt(a, b, w=600):
    (lo, hi) = (np.searchsorted(b, a - w), np.searchsorted(b, a + w, side='right'))
    sel = np.flatnonzero(hi > lo)
    if not len(sel):
        return np.array([], int)
    n = (hi - lo)[sel]
    starts = lo[sel] - np.r_[0, np.cumsum(n)[:-1]]
    return b[np.repeat(starts, n) + np.arange(n.sum())] - np.repeat(a[sel], n)

def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return np.dot(a, b) / norm if norm > 0 else np.nan

def cc(a, b):
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return (np.nan, np.nan, np.nan)
    a = a.astype(float)
    b = b.astype(float)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if not den:
        return (np.nan, np.nan, np.nan)
    v = [np.sum(a[:, max(d, 0):a.shape[1] + min(d, 0)] * b[:, max(-d, 0):b.shape[1] - max(d, 0)]) / den for d in range(-15, 16)]
    where = int(np.argmax(v))
    return (v[where], where - 15, v[15])

def setup():
    ch = pd.read_csv(R / '01_input_check/channels.csv').query('include').set_index('channel')
    rec = pd.read_csv(R / '01_input_check/recording_summary.csv').iloc[0]
    rawpath = CACHE
    assert rec.sample_rate_hz == FS and (not rec.gaps_in_valid_recording) and (not rec.overlaps_in_valid_recording)
    assert rawpath.stat().st_size == int(rec.valid_samples) * len(ch) * 4
    voltage = np.memmap(rawpath, dtype='float32', mode='r', shape=(int(rec.valid_samples), len(ch)))
    ev = pd.read_csv(R / '05_waveforms/waveform_events.csv')
    a = pd.read_csv(R / '06_sorting/cluster_assignments.csv')
    f = pd.read_csv(F / 'footprint_units.csv').set_index('unit_id').sort_index()
    main = pd.read_csv(F / 'main_spikes.csv')
    pairs = pd.read_csv(F / 'footprint_pairs.csv')
    flags = pd.read_csv(F / 'shared_r60_set11_unit_flags.csv').set_index('unit_id')
    sig = sha(R / '06_sorting/cluster_assignments.csv')
    assert sig == json.loads((F / 'step1.json').read_text())['sorting_signature']
    assert set(pd.read_csv(R / '07_quality/group_metrics.csv').sorting_signature) == {sig}
    assert ev.event_id.is_unique and a.event_id.is_unique and (len(ev) == len(a) == 251607)
    ev['waveform_row'] = np.arange(len(ev))
    ev = ev.merge(a, on=['event_id', 'channel'], validate='one_to_one').sort_values('waveform_row')
    assert len(ev) == 251607 and len(ev.groupby(['channel', 'cluster'])) == 1453
    ev['unit_id'] = ['CH%02d_C%d' % (c, k) for (c, k) in zip(ev.channel, ev.cluster)]
    assert np.allclose(ev.time_seconds * FS, ev.sample_index, atol=1e-06, rtol=0)
    keyed = ev.set_index('event_id').loc[main.event_id]
    for col in ['unit_id', 'waveform_row', 'sample_index', 'channel', 'cluster']:
        assert np.array_equal(keyed[col], main[col])
    assert main.event_id.is_unique and set(main.unit_id) == set(flags.index) == set(f.index) and (len(f) == 411)
    assert len(main) == 91516 and (main.groupby('unit_id').size() == f.spikes).all()
    assert (flags.status == 'removed').sum() == 7 and (flags.status == 'retained').sum() == 404
    assert (R / 'main_selection/main_spikes.csv').read_bytes() == (F / 'main_spikes.csv').read_bytes()
    e = ev[ev.unit_id.isin(f.index)].copy()
    g = {u: v.sort_values(['sample_index', 'event_id']) for (u, v) in e.groupby('unit_id')}
    keys = list(f.index)

    def distance(a, b):
        return np.linalg.norm(ch.loc[int(f.at[a, 'channel']), ['map_x', 'map_y']].to_numpy(float) - ch.loc[int(f.at[b, 'channel']), ['map_x', 'map_y']].to_numpy(float))
    xy = ch.loc[f.channel, ['map_x', 'map_y']].to_numpy()
    dd = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    exp = {(keys[i], keys[j]) for (i, j) in zip(*np.where(np.triu(dd <= 60, 1)))}
    assert len(pairs) == len(exp) == 24080 and set(zip(pairs.unit_a, pairs.unit_b)) == exp
    look_idx = {k: i for (i, k) in enumerate(keys)}
    assert np.allclose([dd[look_idx[a], look_idx[b]] for (a, b) in zip(pairs.unit_a, pairs.unit_b)], pairs.main_contact_distance)
    shared = set()
    for (u, row) in flags.query('status=="removed"').iterrows():
        for v in [row.removed_in_favour_of, row.partner_of_max]:
            shared.add(tuple(sorted((u, v))))
    extra = []
    for (a, b) in sorted(shared - exp):
        (ca, cb) = (f.loc[a, C].to_numpy(int), f.loc[b, C].to_numpy(int))
        (cm, ia, ib) = np.intersect1d(ca, cb, return_indices=True)
        cols = [f'p2p_uv_{i}' for i in range(6)]
        (xa, xb) = (f.loc[a, cols].to_numpy(float), f.loc[b, cols].to_numpy(float))
        extra.append([
            a,
            b,
            distance(a, b),
            cosine(xa, xb),
            len(cm),
            '|'.join(map(str, cm)),
            cosine(xa[ia], xb[ib])
        ])
    pairs = pd.concat([pairs, pd.DataFrame(extra, columns=pairs.columns)], ignore_index=True)
    pairs['old_flag_pair'] = [(a, b) in shared for (a, b) in zip(pairs.unit_a, pairs.unit_b)]
    pairs.insert(0, 'pair_id', np.arange(len(pairs)))
    waves = np.load(R / '05_waveforms/waveforms.npy', mmap_mode='r')
    assert waves.shape == (251607, 6, 91)
    audited = 0
    err = 0.0
    for (u, v) in g.items():
        assert np.array_equal(v[C].drop_duplicates().values, f.loc[[u], C].to_numpy(int))
        chan = ch.index.get_indexer(f.loc[u, C].to_numpy(int))
        assert (chan >= 0).all()
        for block in np.array_split(np.arange(len(v)), max(1, (len(v) + 127) // 128)):
            t = v.sample_index.values[block]
            row = v.waveform_row.values[block]
            raw = voltage[(t[:, None] + OFF)[:, :, None], chan].transpose(0, 2, 1)
            err = max(err, float(np.max(abs(raw - waves[row]))))
            audited += len(t)
    assert err < 0.0001
    return (
        ch,
        rec,
        voltage,
        g,
        f,
        main,
        pairs,
        flags,
        dict(
            signature=sig,
            all_wave_events=len(ev),
            pre_events=audited,
            max_abs_uv_error=err,
            main_events=len(main),
            extra_pairs=len(extra),
            preprocessed_path=str(rawpath)
        )
    )

def run():
    (ch, rec, vol, g, f, main, p, flags, audit) = setup()
    (O / 'identity_check.json').write_text(json.dumps(audit, indent=2))
    n = len(p)
    cols = [np.union1d(f.loc[a, C].to_numpy(int), f.loc[b, C].to_numpy(int)) for (a, b) in zip(p.unit_a, p.unit_b)]
    contact = np.full((n, 12), -1, dtype='int16')
    for (i, x) in enumerate(cols):
        contact[i, :len(x)] = x
    np.save(O / 'template_contacts.npy', contact)
    store = np.lib.format.open_memmap(
        O / 'pair_templates_uv.npy',
        mode='w+',
        dtype=np.float32,
        shape=(n, 2, 12, 91)
    )
    store[:] = np.nan
    count = np.zeros((n, 2, 2), int)
    controls = []
    split_templates = []
    T = {u: v.sample_index.to_numpy('int64') for (u, v) in g.items()}
    for (seq, (u, v)) in enumerate(sorted(g.items())):
        times = T[u]
        idx = ch.index.get_indexer(f.loc[u, C].to_numpy(int))
        rng = np.random.default_rng(11 + seq)
        order = rng.permutation(len(v))
        priority = np.argsort(order)

        def sample(ids):
            return np.sort(ids[np.argsort(priority[ids])[:128]])

        def templ(ids, ci):
            if not len(ids):
                return np.full((len(ci), 91), np.nan, dtype=np.float32)
            return np.median(vol[(times[ids, None] + OFF)[:, :, None], ci], axis=0).T
        base = independent(times, np.array([], int))
        defsel = sample(base)
        med = templ(defsel, np.arange(len(ch)))
        halves = [sample(base[mask]) for mask in [times[base] < rec.valid_samples / 2, times[base] >= rec.valid_samples / 2]]
        (ha, hb) = (templ(s, idx) for s in halves)
        (sc, shift, _) = cc(ha, hb)
        controls.append([u, len(times), len(halves[0]), len(halves[1]), sc, shift])
        split_templates.append([ha, hb])
        for (side, (selfcol, othercol)) in enumerate([('unit_a', 'unit_b'), ('unit_b', 'unit_a')]):
            for i in p.index[p[selfcol] == u]:
                eligible = independent(times, T[p.at[i, othercol]])
                ids = sample(eligible)
                ci = ch.index.get_indexer(cols[i])
                count[i, side] = [len(eligible), len(ids)]
                store[i, side, :len(ci)] = med[ci] if np.array_equal(ids, defsel) else templ(ids, ci)
        if seq % 60 == 0:
            print('Independent templates completed', seq + 1, '/411', flush=True)
    store.flush()
    np.save(O / 'split_templates_uv.npy', np.array(split_templates))
    ctrl = pd.DataFrame(controls, columns=[
        'unit_id',
        'pre_events',
        'half_early_n',
        'half_late_n',
        'half_cc',
        'half_shift_samples'
    ])
    ctrl.to_csv(O / 'same_unit_controls.csv', index=False)
    out = []
    all_hist = []
    for r in p.itertuples():
        i = r.pair_id
        (ka, kb) = (r.unit_a, r.unit_b)
        (a, b) = (T[ka], T[kb])
        (ta, tb) = store[i, :, :len(cols[i])]
        (coef, shift, zero) = cc(ta, tb)
        spatial = cosine(np.ptp(ta, axis=1), np.ptp(tb, axis=1))
        (ia, ib) = match(a, b)
        lags = b[ib] - a[ia]
        dt = all_dt(a, b)
        h = np.bincount(lags + 15, minlength=31)
        ab = np.abs(dt)
        central = ((ab > 30) & (ab < 90)).sum()
        flank = ((ab > 150) & (ab <= 600)).sum()
        ptime = float(binom.cdf(central, central + flank, 59 / 509))
        ccg = np.histogram(dt, np.arange(-607.5, 608, 15))[0]
        all_hist.append(ccg)
        diff = np.diff(np.sort(np.r_[a, b]))
        out.append(dict(
            pre_a=len(a),
            pre_b=len(b),
            independent_a=count[i, 0, 0],
            independent_b=count[i, 1, 0],
            template_a_n=count[i, 0, 1],
            template_b_n=count[i, 1, 1],
            physical_union_n=len(cols[i]),
            physical_union_ids='|'.join(map(str, cols[i])),
            union_footprint_cosine=spatial,
            waveform_cc=coef,
            align_b_shift_samples=shift,
            align_b_shift_ms=shift / 30,
            cc_zero_lag=zero,
            matched=len(ia),
            frac_a=len(ia) / len(a),
            frac_b=len(ia) / len(b),
            match_dt_p10_ms=np.quantile(lags, 0.1) / 30 if len(lags) else np.nan,
            match_dt_median_ms=np.median(lags) / 30 if len(lags) else np.nan,
            match_dt_p90_ms=np.quantile(lags, 0.9) / 30 if len(lags) else np.nan,
            matched_dt_hist='|'.join(map(str, h)),
            frac_match_lag_within2_of_cc=float(np.mean(abs(lags - shift) <= 2)) if len(lags) and np.isfinite(shift) else np.nan,
            cross_1_3ms=central,
            flank_5_20ms=flank,
            expected_1_3_from_flanks=flank * 59 / 450,
            dip_p=ptime,
            union_isi_lt3=int(sum(diff < 90)),
            union_isi_lt3_fraction=float(np.mean(diff < 90)),
            same_channel=f.at[ka, 'channel'] == f.at[kb, 'channel']
        ))
    p = pd.concat([p, pd.DataFrame(out)], axis=1)
    p.to_csv(O / 'pair_measurements.csv', index=False)
    np.save(O / 'ccg_counts.npy', np.asarray(all_hist, dtype=np.int32))
    print('Measurements completed', len(p), flush=True)
if __name__ == '__main__':
    run()
