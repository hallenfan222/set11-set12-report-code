import numpy as np
import pandas as pd
from pathlib import Path

def todict(frame, unit):
    return {u: np.sort(g.sample_index.to_numpy(np.int64)) for (u, g) in frame.groupby(unit)}

def cover(a, b):
    if len(b) == 0:
        return np.zeros(len(a), dtype=bool)
    ix = np.searchsorted(b, a - 12)
    return (ix < len(b)) & (b[np.minimum(ix, len(b) - 1)] <= a + 12)

def band(count, total):
    if not count:
        return '0'
    if 10 * count < total:
        return '(0,10%)'
    if 2 * count < total:
        return '[10%,50%)'
    return '>=50%'

def coincidence_counts(trains, half_samples):
    n = len(trains)
    C = np.zeros((n, n), dtype=int)
    for (i, a) in enumerate(trains):
        for (j, b) in enumerate(trains):
            if i == j:
                continue
            lo = np.searchsorted(b, a - half_samples, side='left')
            hi = np.searchsorted(b, a + half_samples, side='right')
            C[i, j] = int(np.count_nonzero(hi > lo))
    return C

def shared_event_filter(n_spikes, C, threshold):
    n = len(n_spikes)
    frac = C / np.maximum(n_spikes[:, None], 1)
    flagged = (frac >= threshold) | (frac.T >= threshold)
    order = np.lexsort((np.arange(n), -n_spikes))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    removed_by = {}
    for i in order:
        if i in removed_by:
            continue
        for j in np.flatnonzero(flagged[i]):
            if j != i and j not in removed_by and (rank[j] > rank[i]):
                removed_by[int(j)] = int(i)
    return (removed_by, frac)

def screen(events):
    trains = todict(events, 'unit_id')
    ids = list(trains)
    n = np.array([len(t) for t in trains.values()])
    counts = coincidence_counts(list(trains.values()), 15)
    (removed, fraction) = shared_event_filter(n, counts, 0.5)
    rows = []
    for (i, uid) in enumerate(ids):
        other = np.flatnonzero(np.arange(len(ids)) != i)
        j = other[np.argmax(fraction[i, other])] if len(other) else None
        rows.append(dict(
            unit_id=uid,
            spikes=n[i],
            max_coincident_fraction=fraction[i, j] if j is not None else np.nan,
            partner_of_max=ids[j] if j is not None else '',
            status='flagged' if i in removed else 'retained',
            removed_in_favour_of=ids[removed[i]] if i in removed else ''
        ))
    return pd.DataFrame(rows)

def sensitivity(pairs, flags):
    excluded = set(flags.loc[flags.status.eq('flagged'), 'unit_id'])
    keep = pairs.loc[~pairs.unit_a.isin(excluded) & ~pairs.unit_b.isin(excluded)].copy()
    order = keep.p_peak.sort_values().index
    adjusted = keep.loc[order, 'p_peak'].to_numpy() * np.arange(len(keep), 0, -1)
    keep.loc[order, 'p_holm'] = np.minimum(1, np.maximum.accumulate(adjusted))
    keep['significant'] = keep.p_holm < 0.05
    return keep
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('spikes', type=Path)
    p.add_argument('--pairs', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    flags = screen(pd.read_csv(a.spikes))
    flags.to_csv(a.out / 'shared_event_flags.csv', index=False)
    if a.pairs:
        sensitivity(pd.read_csv(a.pairs), flags).to_csv(a.out / 'pair_summary.csv', index=False)
