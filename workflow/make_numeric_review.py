import sys
import numpy as np
import pandas as pd
COLS = dict(
    pos='num_positive_peaks',
    neg='num_negative_peaks',
    ptd='peak_to_trough_duration',
    flat='waveform_baseline_flatness',
    ratio='peak_after_to_trough_ratio',
    amp='amplitude_median',
    snr='snr'
)

def main(group_metrics, bombcell_csv, out_csv):
    g = pd.read_csv(group_metrics)
    b = pd.read_csv(bombcell_csv)
    missing = [c for c in COLS.values() if c not in b.columns]
    if missing or not {'channel', 'cluster'} <= set(b.columns):
        sys.exit(f'Bombcell table needs channel, cluster and {list(COLS.values())}.\nMissing: {missing}\nColumns present: {list(b.columns)}')
    m = g[[
        'channel',
        'cluster',
        'sorting_signature',
        'events',
        'silhouette_mean'
    ]].merge(b[['channel', 'cluster', *COLS.values()]], on=['channel', 'cluster'], how='left', validate='one_to_one')
    keys = ['channel', 'cluster']
    if set(map(tuple, g[keys].values)) != set(map(tuple, b[keys].values)):
        raise ValueError('Bombcell group identities differ from the GMM grouping')
    c = COLS
    ptd = m[c['ptd']]
    noise_ok = (m[c['pos']] <= 2) & (m[c['neg']] <= 1) & ptd.between(0.0001, 0.00115) & (m[c['flat']] <= 0.5) & (m[c['ratio']] <= 0.8)
    mua_ok = (m[c['amp']].abs() >= 30) & (m[c['snr']] >= 5)
    sep_ok = m.silhouette_mean > 0
    out = pd.DataFrame({
        'channel': m.channel,
        'cluster': m.cluster,
        'sorting_signature': m.sorting_signature,
        'artifact': 'no',
        'physiology': np.where(noise_ok, 'yes', 'no'),
        'shape': np.where(noise_ok & mua_ok, 'yes', 'no'),
        'separation': np.where(sep_ok, 'yes', 'no')
    })
    out['reason'] = 'numeric: noise5=' + noise_ok.astype(int).astype(str) + ' amp_snr=' + mua_ok.astype(int).astype(str) + ' sil>0=' + sep_ok.astype(int).astype(str)
    out.loc[m.events < 2, ['physiology', 'separation']] = ''
    out.to_csv(out_csv, index=False)
    print(out[['physiology', 'shape', 'separation']].apply(pd.Series.value_counts).fillna(0).astype(int))
    print('single_unit candidates before the 3 ms ISI rule:', int(((out['shape'] == 'yes') & (out.separation == 'yes')).sum()))
if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('usage: make_numeric_review.py GROUP_METRICS BOMBCELL_CSV OUT_CSV')
    main(*sys.argv[1:])
