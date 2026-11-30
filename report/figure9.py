import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot(pairs, correlograms, flags, out):
    table = pd.read_csv(pairs)
    saved = np.load(correlograms)
    keys = list(zip(saved['unit_a'], saved['unit_b']))
    assert keys == list(zip(table.unit_a, table.unit_b))
    near = pd.read_csv(flags)
    near = {frozenset((r.unit_id, r.removed_in_favour_of))
            for r in near.itertuples() if r.status == 'flagged'}
    selected = table.loc[table.significant].copy()
    assert len(selected) == 8, 'Figure 9 uses the eight significant Set11 A-union-B pairs.'
    lag = saved['lag_ms']
    counts = saved['counts']
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 12.5), sharex=True)
    for ax, (i, row) in zip(axes.flat, selected.iterrows()):
        duplicate = frozenset((row.unit_a, row.unit_b)) in near
        color = '#b8651b' if duplicate else '#3c6d8b'
        ax.bar(lag, counts[i], width=.9, color=color)
        ax.axvline(0, color='black', linestyle=':', linewidth=.8)
        ax.set_title(f'{row.unit_a} vs {row.unit_b}', loc='left', fontsize=12)
        peak = lag[np.argmax(counts[i])]
        ax.text(.98, .92, f'peak {peak:+.0f} ms  |  p_Holm = {row.p_holm:.4f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=10)
        if duplicate:
            ax.text(.02, .84, 'near-duplicate pair', color=color,
                    transform=ax.transAxes, va='top', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel('Spike pairs per 1 ms bin')
    for ax in axes[-1]:
        ax.set_xlabel('Lag of second unit relative to first (ms)')
    fig.suptitle('Set 11 A∪B: the 8 pairs significant after Holm correction (1 ms bins)')
    fig.tight_layout(rect=[0, 0, 1, .97])
    out.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(out / f'figure9.{ext}', dpi=200)
    plt.close(fig)
    selected['peak_lag_ms'] = lag[np.argmax(counts[selected.index], axis=1)]
    selected['near_duplicate'] = [frozenset((r.unit_a, r.unit_b)) in near for r in selected.itertuples()]
    selected.to_csv(out / 'figure9_pairs.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('pairs', type=Path)
    p.add_argument('correlograms', type=Path)
    p.add_argument('flags', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    plot(a.pairs, a.correlograms, a.flags, a.out)
