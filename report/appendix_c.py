import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image

def prepare(root, out):
    base = root / 'comparisons/response-properties/set11/AB'
    paths = {
        'curves': root / 'results/09_frequency_response/frequency_responses.csv',
        'tests': root / 'results/09_frequency_response/frequency_summary.csv',
        'spikes': root / 'results/main_selection/main_spikes.csv',
        'trials': root / 'results/08_sound_response/sound_trials.csv',
        'main_text_curves': base / 'set11_AB_by_frequency.csv',
        'main_text_units': base / 'set11_AB_response_properties.csv'
    }
    data = {k: pd.read_csv(p, float_precision='round_trip') for (k, p) in paths.items()}
    (detail, summary) = (data['curves'].copy(), data['tests'].copy())
    ref = data['main_text_curves'].set_index(['unit_id', 'frequency_hz'])
    units = data['main_text_units'].set_index('unit_id')
    (trials, spikes) = (data['trials'], data['spikes'])
    assert len(summary) == 32 and summary.unit_id.is_unique
    assert len(spikes) == 14585 and spikes.event_id.is_unique
    assert set(summary.unit_id) == set(spikes.unit_id) == set(units.index)
    assert len(trials) == 410 and trials.duration_ms.eq(200).all()
    assert trials.groupby('frequency_hz').size().eq(10).all()
    assert len(detail) == 1312 and (not detail.duplicated(['unit_id', 'frequency_hz']).any())
    assert detail.trials_presented.eq(10).all()
    np.testing.assert_array_equal(summary.q_frequency, units.loc[summary.unit_id].q_frequency)
    audit = []
    for row in summary.itertuples():
        uid = row.unit_id
        idx = detail.unit_id.eq(uid)
        d = detail.loc[idx]
        t = np.sort(spikes.loc[spikes.unit_id.eq(uid), 'sample_index'].to_numpy())
        starts = trials.onset_sample.to_numpy()
        pre = np.searchsorted(t, starts) - np.searchsorted(t, starts - 6000)
        tone = np.searchsorted(t, starts + 6000) - np.searchsorted(t, starts)
        counts = trials[['frequency_hz']].assign(pre=pre, tone=tone).groupby('frequency_hz').sum()
        np.testing.assert_array_equal(d.baseline_spikes, counts.loc[d.frequency_hz, 'pre'])
        np.testing.assert_array_equal(d.tone_spikes, counts.loc[d.frequency_hz, 'tone'])
        common = pre.mean() / 0.2
        rate = d.tone_spikes.to_numpy() / (10 * 0.2)
        net = rate - common
        peak = d.tone_spikes.to_numpy() == d.tone_spikes.max()
        expected = ref.loc[[(uid, f) for f in d.frequency_hz]]
        np.testing.assert_allclose(net, expected.net_spikes_s, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(peak, expected.is_observed_peak)
        np.testing.assert_allclose(
            common,
            expected.common_baseline_spikes_per_trial / 0.2,
            rtol=0,
            atol=1e-12
        )
        assert int(peak.sum()) == int(units.loc[uid, 'best_frequency_count'])
        np.testing.assert_allclose(
            net.max(),
            units.loc[uid, 'response_amplitude_spikes_s'],
            rtol=0,
            atol=1e-12
        )
        old_peaks = '|'.join((f'{f:.10g}' for f in d.loc[d.observed_peak, 'frequency_hz']))
        new_peaks = '|'.join((f'{f:.10g}' for f in d.loc[peak, 'frequency_hz']))
        detail.loc[idx, 'baseline_rate_hz'] = common
        detail.loc[idx, 'tone_rate_hz'] = rate
        detail.loc[idx, 'net_rate_hz'] = net
        detail.loc[idx, 'observed_peak'] = peak
        summary.loc[summary.unit_id.eq(uid), 'observed_peak_count'] = int(peak.sum())
        audit.append(dict(
            unit_id=uid,
            events=len(t),
            common_background_rate_hz=common,
            old_peak_frequencies_hz=old_peaks,
            peak_frequencies_hz=new_peaks,
            peak_count=int(peak.sum()),
            peak_net_rate_hz=float(net.max()),
            old_peak_net_rate_hz=row.peak_net_rate_hz,
            q_frequency=row.q_frequency,
            max_difference_from_main_text=float(np.max(np.abs(net - expected.net_spikes_s))),
            curve_matches_main_text=True,
            peaks_match_main_text=True,
            q_unchanged=True
        ))
    checks = pd.DataFrame(audit)
    checks.to_csv(out / 'unit_validation.csv', index=False)
    detail[[
        'unit_id',
        'frequency_hz',
        'trials_presented',
        'baseline_spikes',
        'tone_spikes',
        'baseline_rate_hz',
        'tone_rate_hz',
        'net_rate_hz',
        'observed_peak'
    ]].to_csv(out / 'frequency_curves_common_background.csv', index=False)
    peaks = detail.loc[detail.observed_peak].groupby('unit_id').frequency_hz.agg(list)
    unique = [v[0] for v in peaks if len(v) == 1]
    result = dict(
        units=32,
        events=len(spikes),
        frequencies=41,
        trials=410,
        unique_peaks=len(unique),
        tied_peaks=32 - len(unique),
        median_unique_peak_hz=float(np.median(unique)),
        median_peak_amplitude_hz=float(checks.peak_net_rate_hz.median()),
        min_peak_amplitude_hz=float(checks.peak_net_rate_hz.min()),
        max_peak_amplitude_hz=float(checks.peak_net_rate_hz.max()),
        max_difference_from_main_text=float(checks.max_difference_from_main_text.max()),
        units_with_changed_peak_positions=int((checks.old_peak_frequencies_hz != checks.peak_frequencies_hz).sum()),
        q_values_unchanged=True,
        order=summary.unit_id.tolist(),
        inputs={k: dict(path=str(p.relative_to(root)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for (k, p) in paths.items()}
    )
    (out / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    captions = []
    for i in range(0, len(summary), 6):
        ids = ', '.join(summary.unit_id.iloc[i:i + 6])
        captions.append(f'Figure C{i // 6 + 1}. Frequency responses of Set11 A-union-B units {ids}. Dashed gray: the common mean firing rate across all 410 pre-stimulus 200 ms windows. Green: mean rate during the ten 0-200 ms presentations of each frequency. Blue: stimulus rate minus the common baseline. Circles mark all observed maxima, including ties. The q values are unchanged from the 32-unit frequency-effect test.')
    (out / 'captions.md').write_text('\n\n'.join(captions) + '\n')
    plot_frequency(summary, detail, np.sort(detail.frequency_hz.unique()), out)
    last = out / 'figure_C6.png'
    with Image.open(last) as im:
        im.crop((0, 0, im.width, round(im.height * (1 - 0.5726937)))).save(last, dpi=(300, 300))
    print(json.dumps({k: v for (k, v) in result.items() if k not in ['inputs', 'order']}, indent=2))

def plot_frequency(summary, detail, freq, out):
    from matplotlib.lines import Line2D
    plt.rcParams.update({
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'savefig.facecolor': 'white'
    })
    (base_color, tone_color, net_color, peak_color) = ('#687582', '#167876', '#24569b', '#a24b17')
    xticks = [2, 2.8284271, 4, 5.6568542, 8]
    xticklabels = ['2', '2.83', '4', '5.66', '8']

    def tone_axis(ax):
        ax.set_xscale('log', base=2)
        ax.set_xticks(xticks, xticklabels)
        ax.minorticks_off()
    unit_detail = {k: v for (k, v) in detail.groupby('unit_id')}
    with PdfPages(out / 'frequency_curves.pdf') as pdf:
        for offset in range(0, len(summary), 6):
            (fig, axes) = plt.subplots(3, 2, figsize=(11, 9))
            fig.subplots_adjust(left=0.075, right=0.976, bottom=0.075, top=0.88, hspace=0.49, wspace=0.24)
            fig.suptitle(
                f'Set 11   |   Responses across 41 tone frequencies',
                x=0.075,
                y=0.972,
                ha='left',
                size=16
            )
            fig.legend(handles=[Line2D([], [], color=base_color, ls='--', label='Pre-stimulus'), Line2D([], [], color=tone_color, label='Stimulus'), Line2D([], [], color=net_color, lw=2, label='Net (stimulus minus pre)'), Line2D(
                [],
                [],
                marker='o',
                ls='',
                mfc='none',
                color=peak_color,
                label='All observed net maxima'
            )], loc='upper left', bbox_to_anchor=(0.065, 0.945), frameon=False, ncol=4)
            for (axis, row) in zip(axes.flat, summary.iloc[offset:offset + 6].itertuples()):
                d = unit_detail[row.unit_id]
                x = d.frequency_hz / 1000
                axis.axhline(0, color='#cdd4d9', lw=0.6)
                axis.plot(x, d.baseline_rate_hz, color=base_color, ls='--', lw=1)
                axis.plot(x, d.tone_rate_hz, color=tone_color, lw=1.15)
                axis.plot(x, d.net_rate_hz, color=net_color, lw=1.65)
                axis.scatter(
                    x[d.observed_peak],
                    d.net_rate_hz[d.observed_peak],
                    s=35,
                    facecolors='none',
                    edgecolors=peak_color,
                    zorder=4
                )
                tone_axis(axis)
                axis.set(
                    title=f'{row.unit_id}   |   {row.observed_peak_count} peak freq.   |   q = {row.q_frequency:.3f}',
                    xlabel='Tone frequency (kHz)',
                    ylabel='Rate (spikes/s)'
                )
            for axis in list(axes.flat)[len(summary.iloc[offset:offset + 6]):]:
                axis.set_visible(False)
            fig.text(
                0.975,
                0.025,
                f'{offset // 6 + 1} / {(len(summary) + 5) // 6}',
                ha='right',
                color=base_color
            )
            pdf.savefig(fig)
            fig.savefig(out / f'figure_C{offset // 6 + 1}.png', dpi=300)
            plt.close(fig)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo', type=Path)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.repo.resolve(), args.out.resolve())
