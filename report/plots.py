import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np, pandas as pd
from pathlib import Path
plt.rcParams.update({
    'font.size': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'figure.facecolor': 'white',
    'axes.titlelocation': 'left',
    'axes.titleweight': 'bold'
})
ink = '#234854'
gold = '#cc7128'
teal = '#267d81'

def save(fig, out, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{ext}', dpi=200, bbox_inches='tight', pad_inches=0.16)
    plt.close(fig)

def frequency_axis(ax):
    ax.set_xscale('log', base=2)
    vals = [2, 2 ** 1.5, 4, 2 ** 2.5, 8]
    ax.set_xticks(vals, ['2', '2.83', '4', '5.66', '8'])
    ax.minorticks_off()
    ax.set_xlabel('Tone frequency (kHz)')

def axis_grid(ax):
    ax.grid(axis='y', color='#e1e8e9', lw=0.7)
    ax.set_axisbelow(True)

def plot(nm, root):
    out = root / nm
    d = pd.read_csv(out / f'{nm}_response_properties.csv')
    f = pd.read_csv(out / f'{nm}_by_frequency.csv')
    nu = len(d)
    fq = np.sort(f.frequency_hz.unique())
    ab = nm.endswith('_AB')
    (setname, cohort) = nm.split('_', 1)
    label = setname.replace('set', 'Set ') + ' ' + {'AB': 'A ∪ B', 'MUA_B': 'MUA B', 'MUA_all': 'MUA all'}[cohort]
    noun = 'unit' if ab else 'group'
    title = f'{label}  ·  {nu} {noun}' + ('s' if nu != 1 else '')
    if nu == 1:
        (fig, ax) = plt.subplots(figsize=(7.8, 3.8), layout='constrained')
        f = f.sort_values('frequency_hz')
        x = f.frequency_hz / 1000
        ax.fill_between(
            x,
            f.curve_ci95_low,
            f.curve_ci95_high,
            color='#aed3cf',
            alpha=0.8,
            label='Pointwise 95% bootstrap CI'
        )
        ax.plot(x, f.net_spikes_s, 'o-', color=ink, lw=1.55, ms=3.2, label='Net response')
        ax.axhline(0, color='gray', lw=0.8, ls='--')
        frequency_axis(ax)
        axis_grid(ax)
        ax.set(title=f'{title}  |  {d.unit_id.iloc[0]}', ylabel='Net response (spikes/s)')
        ax.legend(frameon=False, ncol=2, loc='upper left')
        save(fig, out, nm + '_frequency_curve')
        return
    df = d.assign(sort_bf=d.best_frequencies_hz.astype(str).str.split('|', regex=False).str[0].astype(float)).sort_values(['sort_bf', 'unit_id'])
    grid = f.pivot(index='unit_id', columns='frequency_hz', values='net_spikes_s').loc[df.unit_id, fq]
    mat = grid.to_numpy()
    den = np.max(abs(mat), axis=1, keepdims=True)
    scaled = np.divide(mat, den, out=np.zeros_like(mat), where=den != 0)
    h = max(4.0, nu * 0.118 + 1.45)
    (fig, ax) = plt.subplots(figsize=(8.9, h), layout='constrained')
    im = ax.imshow(scaled, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', interpolation='nearest')
    ax.set_yticks(
        np.arange(nu),
        [str(u) + (' *' if t else '') for (u, t) in zip(df.unit_id, df.tuned)],
        fontsize=6.1
    )
    ax.tick_params(axis='y', length=0)
    ticks = np.arange(0, 41, 5)
    ax.set_xticks(ticks, [f'{x / 1000:.2f}'.rstrip('0').rstrip('.') for x in fq[ticks]])
    ax.set(xlabel='Tone frequency (kHz)', title=title + '  |  normalized net responses')
    ax.set_ylabel('Sorted by observed peak frequency (lowest tied frequency for ordering)')
    fig.colorbar(im, ax=ax, shrink=min(0.9, 2.5 / h), label='Net response / row maximum absolute response')
    save(fig, out, nm + '_heatmap')
    (fig, ax) = plt.subplots(figsize=(7.8, 3.9), layout='constrained')
    unique = d.loc[d.best_frequency_hz.notna()]
    xx = np.arange(len(fq))
    vals = []
    for tuned in [False, True]:
        values = unique.loc[unique.tuned.eq(tuned), 'best_frequency_hz'].to_numpy()
        mapping = np.isclose(values[:, None], fq[None, :], rtol=0, atol=1e-08)
        assert np.all(mapping.sum(axis=1) == 1), 'Each best frequency must match exactly one original tone'
        vals.append(mapping.sum(axis=0))
    ax.bar(xx, vals[0], width=0.85, color=teal, label=f'Not tuned ({int(vals[0].sum())})')
    ax.bar(xx, vals[1], bottom=vals[0], width=0.85, color=gold, label=f'Tuned ({int(vals[1].sum())})')
    ax.set_xticks(ticks, [f'{x / 1000:.2f}'.rstrip('0').rstrip('.') for x in fq[ticks]])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis_grid(ax)
    ax.set(
        xlabel='Observed best frequency (kHz)',
        ylabel='Count',
        title=title + f'  |  unique peaks ({nu - len(unique)} tied)'
    )
    ax.legend(frameon=False)
    save(fig, out, nm + '_best_frequency')
    (fig, ax) = plt.subplots(figsize=(8.4, 4.1), layout='constrained')
    ranked = d.sort_values(['response_amplitude_spikes_s', 'unit_id'])
    xx = np.arange(1, nu + 1)
    for (flag, color, m, lbl) in [(False, ink, 'o', 'Not tuned'), (True, gold, '^', 'Tuned')]:
        sub = ranked.tuned.eq(flag)
        a = ranked[sub]
        x = xx[sub.to_numpy()]
        ax.vlines(x, a.amplitude_ci95_low, a.amplitude_ci95_high, color=color, lw=0.7, alpha=0.48)
        ax.scatter(
            x,
            a.response_amplitude_spikes_s,
            color=color,
            s=12 if nu > 80 else 24,
            marker=m,
            label=lbl
        )
    ax.axhline(0, lw=0.7, ls='--', color='gray')
    axis_grid(ax)
    ax.set(
        xlabel='Rank by observed amplitude',
        ylabel='Peak net response (spikes/s)',
        title=title + '  |  amplitude and 95% bootstrap CI'
    )
    ax.legend(frameon=False)
    save(fig, out, nm + '_amplitude')
    (fig, ax) = plt.subplots(figsize=(7.5, 3.8), layout='constrained')
    defined = d.span_octaves.dropna()
    bins = np.linspace(0, 2.001, 17)
    ax.hist(defined, bins=bins, color=teal, edgecolor='white')
    ax.set_xlim(-0.04, 2.05)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis_grid(ax)
    ax.set(
        xlabel='Highest / lowest responsive frequency (octaves, log₂ ratio)',
        ylabel='Count',
        title=title + f'  |  response span ({nu - len(defined)} undefined)'
    )
    save(fig, out, nm + '_response_span')
    (fig, ax) = plt.subplots(figsize=(7.8, 4), layout='constrained')
    have = d.max_vs.notna()
    hi = d.rayleigh_at_max_vs.gt(13.8)
    for (mask, fc, lab) in [(have & ~hi, 'none', 'Rayleigh ≤ 13.8'), (have & hi, ink, 'Rayleigh > 13.8')]:
        ax.scatter(
            d.loc[mask, 'max_vs_frequency_hz'] / 1000,
            d.loc[mask, 'max_vs'],
            s=34,
            facecolors=fc,
            edgecolors=ink,
            linewidths=0.9,
            alpha=0.72,
            label=lab
        )
    ax.axhline(0.1, color=gold, ls='--', lw=1.2, label='VS = 0.1')
    frequency_axis(ax)
    axis_grid(ax)
    ax.set_ylim(-0.04, 1.07)
    ax.set(ylabel='Maximum vector strength', title=title + '  |  synchrony at the observed maximum')
    ax.legend(frameon=False, ncol=3, fontsize=9, loc='lower left', bbox_to_anchor=(0, 1.005))
    ax.set_title(title + '  |  synchrony at the observed maximum', pad=31)
    save(fig, out, nm + '_max_vs')
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('results', type=Path)
    a = p.parse_args()
    for name in ['set11_AB', 'set11_MUA_B', 'set11_MUA_all', 'set12_AB', 'set12_MUA_B', 'set12_MUA_all']:
        plot(name, a.results)
