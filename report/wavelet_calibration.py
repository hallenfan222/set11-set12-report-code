from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_curve, roc_auc_score

def read(path):
    return pd.read_csv(path)

def save(filename, obj):
    (OUT / filename).write_text(json.dumps(obj, indent=2))

def near_pairs(samples):
    order = np.argsort(samples, kind='stable')
    t = samples[order]
    i = np.arange(len(t))
    n = np.searchsorted(t, t + 1, side='right') - i - 1
    a = np.repeat(i, n)
    b = np.arange(n.sum()) + np.repeat(i + 1 - (np.cumsum(n) - n), n)
    return (order[a], order[b])

def haar(w):
    a = w.astype(float)
    details = []
    for _ in range(5):
        if a.shape[1] % 2:
            a = np.column_stack([a, a[:, -1]])
        (l, r) = (a[:, ::2], a[:, 1::2])
        details.append((l - r) / np.sqrt(2))
        a = (l + r) / np.sqrt(2)
    return np.concatenate([a, *reversed(details)], axis=1)[:, :37]

def ks_features(z):
    scores = []
    for col in z.T:
        clipped = np.sort(col[np.abs(col - col.mean()) < 3 * col.std(ddof=1)])
        if len(clipped) <= 10 or clipped.std(ddof=1) == 0:
            scores.append(0.0)
            continue
        (val, count) = np.unique(clipped, return_counts=True)
        cdf = count.cumsum() / len(clipped)
        normal = ndtr((val - clipped.mean()) / clipped.std(ddof=1))
        scores.append(max(abs(cdf - normal).max(), abs(np.r_[0, cdf[:-1]] - normal).max()))
    return (np.array(scores), np.argsort(scores, kind='stable')[::-1][:10])

def member_waves(peaks, wave_records, waves, channels):
    parent = wave_records.set_index('event_id').loc[peaks.event_id]
    rows = parent.waveform_row.to_numpy()
    delta = peaks.sample_index.to_numpy() - parent.sample_index.to_numpy()
    cols = parent[[f'contact_{i}' for i in range(6)]].to_numpy()
    mask = cols == peaks.channel.to_numpy()[:, None]
    which = mask.argmax(1)
    off = 30 + delta[:, None] + np.arange(-18, 19)
    ok = mask.any(1) & (off[:, 0] >= 0) & (off[:, -1] < 91)
    out = np.empty((len(peaks), 37), dtype='float32')
    out[ok] = waves[rows[ok, None], which[ok, None], off[ok]]
    missing = np.flatnonzero(~ok)
    if len(missing):
        ch = channels.query('include')
        chan_index = pd.Index(ch.channel)
        dtype = np.dtype([
            ('time', '<i8'),
            ('count', '<u2'),
            ('record', '>u2'),
            ('samples', '>i2', (1024,)),
            ('marker', 'u1', (10,))
        ])
        maps = [np.memmap(RAW / 'Spike Data' / name, mode='r', offset=1024, dtype=dtype) for name in ch.file]
        sos = butter(3, [300, 6000], btype='bandpass', fs=30000, output='sos')
        n = int(read(R / '01_input_check/recording_summary.csv').valid_samples.iloc[0])
        times = peaks.sample_index.to_numpy()
        channels_idx = chan_index.get_indexer(peaks.channel)
        for block in np.unique(times[missing] // 300000):
            q = missing[times[missing] // 300000 == block]
            start = block * 300000
            l = max(0, start - 3000)
            r = min(n, start + 303000)
            raw = np.stack([m['samples'][l // 1024:(r + 1023) // 1024].reshape(-1)[l % 1024:l % 1024 + r - l] for m in maps]).astype('float32') * ch.gain_uv_per_adc.to_numpy('float32')[:, None]
            bp = sosfiltfilt(sos, raw, axis=1).astype('float32')
            ix = times[q, None] - l + np.arange(-18, 19)
            assert ix.min() >= 0 and ix.max() < r - l and (channels_idx[q].min() >= 0)
            out[q] = bp[channels_idx[q, None], ix] - np.median(bp[:, ix], axis=0)
    err = float(np.max(abs(out[:, 18] - peaks.amplitude_uv.to_numpy())))
    assert err < 0.002, err
    return (out, dict(
        unique_peaks=len(peaks),
        reused=int(ok.sum()),
        from_raw=len(missing),
        max_peak_error_uv=err
    ))

def calibrate(pre, eligible, xy, peaks, records, waves, channels):
    rng = np.random.default_rng(11)
    mem = peaks[peaks.event_id.isin(eligible)].reset_index(drop=True)
    ch = mem.channel.to_numpy()
    ev = mem.event_id.to_numpy()
    (a, b) = near_pairs(mem.sample_index.to_numpy())
    mask = (ev[a] == ev[b]) & (ch[a] != ch[b]) & (np.linalg.norm(xy[ch[a]] - xy[ch[b]], axis=1) <= 30)
    (a, b) = (a[mask], b[mask])
    N = len(a)
    take = rng.choice(N, min(10000, N), replace=False)
    (a, b) = (a[take], b[take])
    used = np.unique(np.r_[a, b])
    (positive, audit) = member_waves(mem.iloc[used], records, waves, channels)
    c = haar(positive)
    (ca, cb) = (c[np.searchsorted(used, a)], c[np.searchsorted(used, b)])
    neg = pre[pre.event_id.isin(eligible)].reset_index(drop=True)
    ch = neg.channel.to_numpy()
    time = neg.sample_index.to_numpy()
    sampled = {}
    while len(sampled) < 10000:
        (i, j) = rng.integers(0, len(neg), size=(2, 20000))
        ok = (abs(time[i] - time[j]) > 15) & (np.linalg.norm(xy[ch[i]] - xy[ch[j]], axis=1) > 60)
        for (k, l) in zip(i[ok], j[ok]):
            sampled[min(k, l), max(k, l)] = None
            if len(sampled) == 10000:
                break
    (i, j) = np.array(list(sampled)).T
    rows = neg.waveform_row.to_numpy()
    (na, nb) = [haar(waves[rows[k], 0, 12:49]) for k in [i, j]]
    (scores, idx) = ks_features(np.vstack([ca, cb, na, nb]))
    distance = lambda x, y: np.linalg.norm(x[:, idx] - y[:, idx], axis=1)
    dist = np.r_[distance(ca, cb), distance(na, nb)]
    truth = np.r_[np.ones(len(a)), np.zeros(len(i))]
    (fpr, tpr, cut) = roc_curve(truth, -dist, drop_intermediate=False)
    cost = fpr ** 2 + (1 - tpr) ** 2
    pos = np.flatnonzero((cost == cost[np.isfinite(cut)].min()) & np.isfinite(cut))[0]
    T = float(-cut[pos])
    meta = pd.concat([pd.DataFrame(dict(
        proxy='same_event',
        peak_a=mem.peak_id.to_numpy()[a],
        peak_b=mem.peak_id.to_numpy()[b],
        event_a=ev[a],
        event_b=ev[b],
        channel_a=mem.channel.to_numpy()[a],
        channel_b=mem.channel.to_numpy()[b],
        sample_a=mem.sample_index.to_numpy()[a],
        sample_b=mem.sample_index.to_numpy()[b]
    )), pd.DataFrame(dict(proxy='distant', peak_a=neg.peak_id.to_numpy()[i], peak_b=neg.peak_id.to_numpy()[j], event_a=neg.event_id.to_numpy()[i], event_b=neg.event_id.to_numpy()[j], channel_a=ch[i], channel_b=ch[j], sample_a=time[i], sample_b=time[j]))], ignore_index=True)
    meta['coordinate_distance'] = np.linalg.norm(xy[meta.channel_a] - xy[meta.channel_b], axis=1)
    meta['distance'] = dist
    meta['duplicate'] = dist <= T
    meta.to_csv(OUT / 'calibration_pairs.csv', index=False)
    save('calibration.json', dict(
        seed=11,
        reference_positive_available=N,
        n_pos=len(a),
        n_neg=len(i),
        features_zero_based=idx.tolist(),
        ks=scores.tolist(),
        T=T,
        auc=roc_auc_score(truth, -dist),
        confusion=meta.groupby(['proxy', 'duplicate']).size().unstack(fill_value=0).to_dict('index'),
        member_waveforms=audit
    ))
    return (idx, T)
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('snapshot', type=Path)
    p.add_argument('raw', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    (R, RAW, OUT) = (a.snapshot, a.raw, a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    pre = read(R / 'retained_events.csv')
    active = read(R / 'spike_times.csv')
    peaks = read(R / 'peak_members.csv')
    records = read(R / '05_waveforms/waveform_events.csv')
    records['waveform_row'] = np.arange(len(records))
    waves = np.load(R / '05_waveforms/waveforms.npy', mmap_mode='r')
    channels = read(R / '01_input_check/channels.csv')
    xy = np.full((int(channels.channel.max()) + 1, 2), np.nan)
    xy[channels.channel] = channels[['map_x', 'map_y']]
    calibrate(pre, set(active.event_id), xy, peaks, records, waves, channels)
