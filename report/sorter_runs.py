from shared import todict, cover, band
from pathlib import Path
from contextlib import contextmanager
import csv, json, time
import numpy as np
import pandas as pd
import spikeinterface.full as si
from importlib.metadata import version
RUNS = ('local', 'nov02', 'default', 'nofilter')
COHORTS = ('R60_407', 'R60_411')
BINS = ['<1.5', '[1.5,2)', '[2,3)', '>=3', 'mixed_members']

@contextmanager
def step(label):
    t = time.monotonic()
    print('START', label, flush=True)
    status = 'ok'
    try:
        yield
    except BaseException:
        status = 'stopped'
        raise
    finally:
        elapsed = round(time.monotonic() - t, 4)
        with (C / 'steps.csv').open('a') as f:
            csv.writer(f).writerow([label, elapsed, status])
        print(label, elapsed, status, flush=True)


def write(rows, name):
    pd.DataFrame(rows).to_csv(C / name, index=False)



def run(ref):
    with (C / 'steps.csv').open('x') as f:
        csv.writer(f).writerow(['step', 'seconds', 'status'])
    with step('load_data'):
        local_obj = si.load(ROOT / 'mountainsort5/full/sorting')
        fs = local_obj.sampling_frequency
        ssort = {'local': local_obj}
        for tag in RUNS[1:]:
            tmp = pd.read_csv(ROOT / 'from_jax' / f'spikes_{tag}.csv')
            ssort[tag] = si.NumpySorting.from_unit_dict(todict(tmp, 'unit_id'), fs)
        ms = {tag: {u: s.get_unit_spike_train(u) for u in s.unit_ids} for (tag, s) in ssort.items()}
        source = pd.read_csv(ref / 'unit_mapping.csv')
        diag = pd.read_csv(ROOT.parent / 'DIAG/diag1_amplitude_vs_threshold.csv')
        source = source.merge(
            diag[['unit_id', 'ratio_bin', 'amp_threshold_ratio']],
            on='unit_id',
            validate='one_to_one'
        )
        trial = pd.read_csv(ref / 'trial_main_events.csv')
        original = pd.read_csv(ROOT.parent / 'results/main_selection/main_spikes.csv')
        rb = {COHORTS[0]: todict(trial, 'trial_unit_id'), COHORTS[1]: todict(original, 'unit_id')}
        rs = {k: si.NumpySorting.from_unit_dict(v, fs) for (k, v) in rb.items()}
        assert len(source) == 411 and all((len(rb[c]) == int(c[-3:]) for c in COHORTS))
        assert set(source.unit_id) == set(rb[COHORTS[1]]) and set(source.trial_unit_id) == set(rb[COHORTS[0]])
        assert len(original) == 91516 and len(trial) == 91148
        bnames = {COHORTS[1]: source.set_index('unit_id').ratio_bin.to_dict(), COHORTS[0]: source.groupby('trial_unit_id').ratio_bin.agg(lambda x: x.iloc[0] if x.nunique() == 1 else 'mixed_members').to_dict()}
        assert set(source.ratio_bin) <= set(BINS)
    summaries = []
    distributions = []
    all_pairs = []
    match_ids = {c: {k: set() for k in RUNS} for c in COHORTS}
    for tag in RUNS:
        for c in COHORTS:
            with step('pairwise_' + tag + '_' + c):
                comp = si.compare_two_sorters(
                    rs[c],
                    ssort[tag],
                    sorting1_name=c,
                    sorting2_name=tag,
                    delta_time=0.4,
                    match_score=0.5
                )
                assert comp.delta_frames == 12
                mat = comp.agreement_scores.rename_axis(index='r60_unit_id', columns='ms5_unit_id')
                frame = mat.stack().rename('score').to_frame()
                frame['coincident_spikes_si'] = comp.match_event_count.stack()
                frame = frame.reset_index()
                frame.insert(0, 'cohort', c)
                frame.insert(0, 'run', tag)
                frame['hungarian_match'] = frame.r60_unit_id.map(comp.hungarian_match_12) == frame.ms5_unit_id
                frame['r60_spikes'] = frame.r60_unit_id.map({u: len(a) for (u, a) in rb[c].items()})
                frame['ms5_spikes'] = frame.ms5_unit_id.map({u: len(a) for (u, a) in ms[tag].items()})
                hits = frame[frame.hungarian_match]
                assert hits.r60_unit_id.is_unique and hits.ms5_unit_id.is_unique and (hits.score >= 0.5).all()
                match_ids[c][tag] = set(hits.r60_unit_id)
                summaries.append(dict(
                    run=tag,
                    cohort=c,
                    ms5_units=len(ms[tag]),
                    r60_units=len(rb[c]),
                    ms5_spikes=sum(map(len, ms[tag].values())),
                    r60_spikes=sum(map(len, rb[c].values())),
                    matches=len(hits),
                    fraction_ms5=len(hits) / len(ms[tag]),
                    fraction_r60=len(hits) / len(rb[c]),
                    possible_pairs=len(frame),
                    pairs_score_ge_05=int((frame.score >= 0.5).sum())
                ))
                for (typ, vals) in [
                    ('all', frame.score),
                    ('matched', hits.score),
                    ('best_per_ms5', mat.max(axis=0)),
                    ('best_per_r60', mat.max(axis=1))
                ]:
                    qq = vals.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist()
                    distributions.append(dict(
                        run=tag,
                        cohort=c,
                        population=typ,
                        n=len(vals),
                        **dict(zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'], qq))
                    ))
                all_pairs.append(frame)
    pp = pd.concat(all_pairs, ignore_index=True)
    pp.to_csv(C / 'pairwise_scores.csv', index=False)
    pp[pp.hungarian_match].to_csv(C / 'pairwise_matches.csv', index=False)
    write(summaries, 'pairwise_summary.csv')
    write(distributions, 'score_distributions.csv')
    with step('multi_four'):
        multic = si.compare_multiple_sorters(
            [ssort[n] for n in RUNS],
            name_list=list(RUNS),
            delta_time=0.4,
            match_score=0.5,
            n_jobs=1
        )
        counts = [dict(at_least=k, si_agreement_units=int(multic.get_agreement_sorting(minimum_agreement_count=k).get_num_units())) for k in (1, 2, 3, 4)]
        groups = []
        from collections import Counter
        for (i, component) in enumerate(multic.subgraphs):
            nodes = list(component.nodes)
            present = Counter((n for (n, u) in nodes))
            groups.append(dict(
                consensus_id=i,
                distinct_runs=len(present),
                node_count=len(nodes),
                **{n: '|'.join((str(u) for (k, u) in sorted(nodes) if k == n)) for n in RUNS}
            ))
        for e in counts:
            e['distinct_run_units'] = sum((g['distinct_runs'] >= e['at_least'] for g in groups))
        write(groups, 'consensus_groups.csv')
        write(counts, 'consensus_counts.csv')
    detail = []
    per_ms = []
    reverse = []
    summary = []
    amp = []
    for tag in RUNS:
        with step('fragmentation_' + tag):
            for (u, a) in ms[tag].items():
                fractions = []
                for (r, b) in rb[COHORTS[0]].items():
                    num = int(cover(a, b).sum())
                    if num:
                        fractions.append((num, len(a)))
                        detail.append(dict(
                            run=tag,
                            ms5_unit_id=u,
                            r60_trial_unit_id=r,
                            ms5_spikes=len(a),
                            covered_ms5_spikes=num,
                            fraction=num / len(a)
                        ))
                counts = {f'n_ge_{pct}pct': sum((100 * num >= pct * den for (num, den) in fractions)) for pct in (5, 10, 20)}
                per_ms.append(dict(
                    run=tag,
                    ms5_unit_id=u,
                    ms5_spikes=len(a),
                    n_r60_with_any=len(fractions),
                    **counts
                ))
    for (tag, group) in pd.DataFrame(per_ms).groupby('run', sort=False):
        for field in ('n_ge_5pct', 'n_ge_10pct', 'n_ge_20pct'):
            v = group[field]
            summary.append(dict(
                run=tag,
                threshold=field,
                n_units=len(v),
                minimum=v.min(),
                median=v.median(),
                maximum=v.max()
            ))
    write(detail, 'fragmentation_nonzero_pairs.csv')
    write(per_ms, 'fragmentation_per_ms5.csv')
    write(summary, 'fragmentation_distribution.csv')
    reverse_summary = []
    with step('reverse_coverage_and_amplitudes'):
        union = {tag: np.unique(np.concatenate(list(ms[tag].values()))) for tag in RUNS}
        union['any_of_four'] = np.unique(np.concatenate(list(union.values())))
        for c in COHORTS:
            matched_any = set.union(*match_ids[c].values())
            for (tag, target) in union.items():
                for (r, b) in rb[c].items():
                    num = int(cover(b, target).sum())
                    reverse.append(dict(
                        cohort=c,
                        run=tag,
                        r60_unit_id=r,
                        spikes=len(b),
                        covered=num,
                        fraction=num / len(b),
                        fraction_bin=band(num, len(b)),
                        ratio_bin=bnames[c][r],
                        matched_this_run=r in (matched_any if tag == 'any_of_four' else match_ids[c][tag]),
                        matched_at_least_once=r in matched_any
                    ))
        df = pd.DataFrame(reverse)
        for ((c, tag), g) in df.groupby(['cohort', 'run'], sort=False):
            bins = g.fraction_bin.value_counts()
            reverse_summary.append(dict(
                cohort=c,
                run=tag,
                units=len(g),
                **{n: int(bins.get(n, 0)) for n in ['0', '(0,10%)', '[10%,50%)', '>=50%']}
            ))
        for c in COHORTS:
            part = df[df.cohort == c]
            for ratio in BINS:
                sub = part[part.ratio_bin == ratio]
                unionrow = sub[sub.run == 'any_of_four']
                d = dict(
                    cohort=c,
                    ratio_bin=ratio,
                    units=len(unionrow),
                    hungarian_at_least_once=int(unionrow.matched_at_least_once.sum()),
                    zero_in_all_four=int((unionrow.covered == 0).sum())
                )
                for tag in RUNS:
                    d['zero_' + tag] = int(((sub.run == tag) & (sub.covered == 0)).sum())
                d['zero_in_at_least_one_run'] = int(sub[(sub.run != 'any_of_four') & (sub.covered == 0)].r60_unit_id.nunique())
                amp.append(d)
        df.to_csv(C / 'reverse_coverage_per_unit.csv', index=False)
        write(reverse_summary, 'reverse_coverage_distribution.csv')
        write(amp, 'amplitude_bin_summary.csv')
    with step('validate'):
        assert len(per_ms) == sum((len(v) for v in ms.values()))
        for d in reverse_summary:
            assert sum((d[k] for k in ('0', '(0,10%)', '[10%,50%)', '>=50%'))) == d['units']
        for c in COHORTS:
            a = [r for r in amp if r['cohort'] == c]
            assert sum((d['units'] for d in a)) == len(rb[c])
            assert sum((d['hungarian_at_least_once'] for d in a)) == len(set.union(*match_ids[c].values()))
        metadata = dict(
            local_SI=version('spikeinterface'),
            local_MS5=version('mountainsort5'),
            from_jax_SI='0.105.4 (sender supplied)',
            from_jax_MS5=None,
            delta_time_ms=0.4,
            half_samples=12,
            match_score=0.5,
            reference_directory=str(ref)
        )
        (C / 'settings.json').write_text(json.dumps(metadata, indent=2) + '\n')
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('si_run', type=Path)
    parser.add_argument('footprint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (ROOT, C) = (args.si_run, args.out)
    C.mkdir(parents=True, exist_ok=True)
    run(args.footprint)
