import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from cap_compare import RUNS, ccols, step, msload, save, cover
import itertools
import matplotlib.pyplot as plt

def cases():
    with step('trace_cases_and_measure_signed_physical_templates'):
        pre = pd.read_csv(C / 'event_lineage.csv.gz')
        byold = dict(tuple(pre.groupby('u30', sort=False)))
        wave = np.load(D[30] / 'results/05_waveforms/waveforms.npy', mmap_mode='r')
        obj = msload()
        cons = pd.read_csv(OLD / 'consensus_groups.csv')
        cons = cons[cons.distinct_runs == 4].set_index('local')
        sc = pd.read_csv(C / 'pairwise_scores.csv')
        ranks = []
        caselist = []
        for k in (8, 5):
            f = sc[(sc.cohort == f'cap{k}') & (sc.run == 'local') & sc.ms5_unit_id.isin(cons.index)]
            for (new, g) in f.groupby('r60_unit_id'):
                sel = g.nlargest(2, 'score')
                ranks.append(dict(
                    cap=k,
                    new_unit=new,
                    ms_a=int(sel.ms5_unit_id.iloc[0]),
                    ms_b=int(sel.ms5_unit_id.iloc[1]),
                    best_score=sel.score.iloc[0],
                    second_score=sel.score.iloc[1]
                ))
            choice = max([s for s in ranks if s['cap'] == k], key=lambda a: a['second_score'])
            caselist.append(('dual', k, choice['new_unit'], [choice['ms_a'], choice['ms_b']]))
        for k in (8, 5):
            caselist += [('split', k, 'CH20_C5', [13]), ('split', k, 'CH50_C3', [32])]
        save(ranks, 'dual_candidate_ranking.csv')
        ds = []
        ss = []
        trows = []
        wavecsv = []
        exclusive = []
        ldonors = []
        for (typ, k, new, mids) in caselist:
            key = f'{typ}_cap{k}_{new}'
            subset = pre[(pre[f'u{k}'] == new) & pre[f'main{k}']].sort_values('sample_index')
            dest = pre[pre[f'u{k}'] == new]
            b = subset.sample_index.to_numpy()
            groups = dict(tuple(subset.groupby('u30')))
            weights = {}
            side_support = {}
            for r in RUNS:
                ids = [int(id if r == 'local' else cons.at[id, r]) for id in mids]
                trains = [obj[r].get_unit_spike_train(id) for id in ids]
                sid = [cover(b, a) for a in trains]
                for (j, (uid, a)) in enumerate(zip(ids, trains)):
                    cand = sc[(sc.cohort == f'cap{k}') & (sc.run == r) & (sc.r60_unit_id == new) & (sc.ms5_unit_id == uid)].iloc[0]
                    hit = cover(a, b)
                    other = sid[1 - j] if typ == 'dual' else np.zeros_like(sid[j])
                    ss.append(dict(
                        case=key,
                        run=r,
                        side=j,
                        consensus_id=int(cons.at[mids[j], 'consensus_id']),
                        ms5_unit_id=uid,
                        ms_n=len(a),
                        new_n=len(b),
                        ms_covered=int(hit.sum()),
                        new_covered=int(sid[j].sum()),
                        new_side_only=int((sid[j] & ~other).sum()),
                        new_both=int((sid[j] & other).sum()),
                        si_match_count=int(cand.coincident_spikes_si),
                        agreement=cand.score,
                        hungarian=cand.hungarian_match,
                        ms_temporally_near_other_ms=int(cover(a, trains[1 - j]).sum()) if typ == 'dual' else None
                    ))
                    for (old, sg) in groups.items():
                        allold = byold[old]
                        srt = np.sort(sg.sample_index.to_numpy())
                        oldmain = allold.loc[allold.main30].sample_index.sort_values().to_numpy()
                        a_hit = cover(a, srt)
                        old_mask = cover(a, oldmain)
                        in_both = np.sort(sg.loc[sg.main30].sample_index.to_numpy())
                        src = sg.sample_index.to_numpy()
                        sg_hit = cover(src, a)
                        other_hit = cover(src, trains[1 - j]) if typ == 'dual' else np.zeros(len(src), bool)
                        exc = int((sg_hit & ~other_hit).sum())
                        ds.append(dict(
                            case=key,
                            run=r,
                            side=j,
                            ms5_unit_id=uid,
                            new_unit=new,
                            old_unit=old,
                            old_label=sg.label30.iloc[0],
                            old_pre_total=len(allold),
                            shared_pre_event_ids=int((allold[f'u{k}'] == new).sum()),
                            new_pre_total=len(dest),
                            old_main_total=len(oldmain),
                            final_new_source_events=len(sg),
                            final_new_source_from_old_main=len(in_both),
                            ms_total=len(a),
                            ms_covered_by_old_main=int(old_mask.sum()),
                            ms_covered_by_transferred=int(a_hit.sum()),
                            ms_covered_by_transferred_old_main=int(cover(a, in_both).sum()),
                            fraction_ms_covered=a_hit.mean(),
                            transferred_events_hit_ms=int(sg_hit.sum()),
                            fraction_transferred_hit_ms=sg_hit.mean(),
                            source_events_this_ms_only=exc
                        ))
                        if r == 'local':
                            weights[old, j] = int(cover(a, in_both).sum())
                            side_support[old, j] = exc
                if r == 'local' and typ == 'dual':
                    timegroups = [subset.loc[sid[0] & ~sid[1]], subset.loc[sid[1] & ~sid[0]]]
            if typ == 'split':
                selected = sorted(groups, key=lambda old: (-weights[old, 0], old))[:2]
            else:
                pairs = itertools.permutations(groups, 2)
                selected = list(max(pairs, key=lambda xy: (min(side_support[xy[0], 0] - side_support[xy[0], 1], side_support[xy[1], 1] - side_support[xy[1], 0]), side_support[xy[0], 0] + side_support[xy[1], 1])))
            for (j, old) in enumerate(selected):
                ldonors.append(dict(case=key, side=j, old_unit=old, new_unit=new))
            if typ == 'split':
                for r in RUNS:
                    uid = int(mids[0] if r == 'local' else cons.at[mids[0], r])
                    a = obj[r].get_unit_spike_train(uid)
                    masks = [cover(a, np.sort(groups[old].sample_index)) for old in selected]
                    exclusive.append(dict(
                        case=key,
                        run=r,
                        ms5_unit_id=uid,
                        ms_total=len(a),
                        old_A=selected[0],
                        old_B=selected[1],
                        A_only=int((masks[0] & ~masks[1]).sum()),
                        B_only=int((masks[1] & ~masks[0]).sum()),
                        both=int((masks[0] & masks[1]).sum()),
                        either=int((masks[0] | masks[1]).sum())
                    ))
            (fig, axes) = plt.subplots(1, 6, figsize=(13, 2.9), sharex=True, sharey=True)

            def templates(parts, labels, kind):
                physical = [list(gg[ccols].iloc[0].astype(int)) for gg in parts]
                for (gg, ids0) in zip(parts, physical):
                    assert np.all(gg[ccols].values == np.array(ids0))
                common = [ch for ch in physical[0] if ch in physical[1]]
                assert len(common) == 6
                templates = []
                halves = []
                event_ns = []
                order = np.array(common)
                axis = np.arange(-30, 61) / 30
                for (i, (gg, label)) in enumerate(zip(parts, labels)):
                    gg = gg.sort_values('sample_index')
                    q = gg.sample_index.to_numpy()
                    oth = np.sort(parts[1 - i].sample_index.to_numpy())
                    near = np.searchsorted(oth, q + 90, 'right') > np.searchsorted(oth, q - 90, 'left')
                    rows = gg.loc[~near, 'waveform_row'].to_numpy(dtype=int)
                    assert len(rows) >= 2, (key, label, len(rows))
                    samples = wave[rows][:, [physical[i].index(ch) for ch in order], :]
                    template = np.median(samples, axis=0)
                    templates.append(template)
                    event_ns.append(len(rows))
                    (aa, bb) = [np.median(w, axis=0) for w in (samples[::2], samples[1::2])]
                    halves.append(float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1]))
                    for (col, ch) in enumerate(order):
                        for (t, v) in zip(axis, template[col]):
                            wavecsv.append(dict(case=key, kind=kind, source=label, contact=ch, time_ms=t, median_uv=v))
                        if kind == 'old_groups':
                            ax = axes[col]
                            ax.plot(axis, template[col], label=label, lw=1.6)
                            ax.set_title(f'CH{ch}')
                            ax.axhline(0, lw=0.4, color='gray')
                (t1, t2) = templates
                peakch = [int(order[np.argmax(np.ptp(a, axis=1))]) for a in templates]
                shifts = range(-12, 13)
                cc = []
                for d in shifts:
                    aa = t1[:, max(0, -d):91 - max(0, d)]
                    bb = t2[:, max(0, d):91 - max(0, -d)]
                    cc.append(float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1]))
                j = int(np.argmax(cc))
                trows.append(dict(
                    case=key,
                    kind=kind,
                    A=labels[0],
                    B=labels[1],
                    n_A=event_ns[0],
                    n_B=event_ns[1],
                    common_contacts=','.join(map(str, common)),
                    CC0=cc[12],
                    maxCC=cc[j],
                    B_lag_samples=list(shifts)[j],
                    half_CC_A=halves[0],
                    half_CC_B=halves[1],
                    max_ptp_A_uv=float(np.ptp(t1, axis=1).max()),
                    max_ptp_B_uv=float(np.ptp(t2, axis=1).max()),
                    max_ptp_contact_A=peakch[0],
                    max_ptp_contact_B=peakch[1]
                ))
            templates([byold[old] for old in selected], selected, 'old_groups')
            if typ == 'dual':
                templates(
                    timegroups,
                    [f'local_MS{mids[0]}_only', f'local_MS{mids[1]}_only'],
                    'new_time_subsets'
                )
            axes[0].set_ylabel('Voltage (µV)')
            axes[0].legend(fontsize=7)
            fig.supxlabel('Time relative to representative event (ms)')
            fig.suptitle(f'cap {k}: {new}  |  cap 30 source templates')
            fig.tight_layout()
            fig.savefig(C / (key + '.png'), dpi=170)
            plt.close(fig)
        save(ds, 'case_source_contributions.csv')
        save(ss, 'case_repeat_runs.csv')
        save(exclusive, 'case_split_exclusive.csv')
        save(ldonors, 'case_selected_old_groups.csv')
        save(trows, 'case_template_comparison.csv')
        save(wavecsv, 'case_signed_templates.csv')
if __name__ == '__main__':
    import cap_compare
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--trial-events', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cap8', type=Path, required=True)
    p.add_argument('--cap5', type=Path, required=True)
    a = p.parse_args()
    cap_compare.configure(a.run, a.out, a.trial_events, a.cap8, a.cap5)
    (C, O, OLD, D) = (cap_compare.C, cap_compare.O, cap_compare.OLD, cap_compare.D)
    cases()
