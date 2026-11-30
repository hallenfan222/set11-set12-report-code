import json, itertools
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from footprint import O, D, R, F, OFF, cc, match, independent
p = pd.read_csv(O / 'pair_measurements.csv')
ctrl = pd.read_csv(O / 'same_unit_controls.csv').set_index('unit_id')
tpl = np.load(O / 'pair_templates_uv.npy', mmap_mode='r')
chs = np.load(O / 'template_contacts.npy')
f = pd.read_csv(F / 'footprint_units.csv').set_index('unit_id')
flags = pd.read_csv(F / 'shared_r60_set11_unit_flags.csv').set_index('unit_id')
p['screen_local'] = p.cosine_6d_local_order >= 0.95
p['screen_original_physical'] = p.cosine_common_physical >= 0.95
p['screen_informative_physical'] = p.screen_original_physical & (p.common_contacts_count >= 2)
p['screen_union'] = p.union_footprint_cosine >= 0.95
p['screen_any_original'] = p.screen_local | p.screen_original_physical
p['review_priority'] = np.select([
    p.old_flag_pair,
    p.screen_informative_physical,
    p.screen_union,
    p.screen_local
], ['previously_flagged', 'multiple_native_contacts', 'expanded_physical_screen', 'native_order_screen'], 'other')
for side in ['a', 'b']:
    for col in ['half_cc', 'half_early_n', 'half_late_n']:
        p[f'{col}_{side}'] = p['unit_' + side].map(ctrl[col])
    p['flag404_' + side] = p['unit_' + side].map(flags.status)
    p['main_channel_' + side] = p['unit_' + side].map(f.channel)
    p['cluster_' + side] = p['unit_' + side].map(f.cluster)
pos = ctrl.query('half_early_n>=10 and half_late_n>=10').half_cc
pos5 = pos.quantile(0.05)
base = (p.common_contacts_count >= 3) & (p.template_a_n >= 10) & (p.template_b_n >= 10)
neg10 = p.loc[base, 'cosine_common_physical'].quantile(0.1)
neg = []
for i in p.index[base & (p.cosine_common_physical <= neg10)]:
    (a, b) = tpl[i, :, :sum(chs[i] >= 0)]
    j = np.argmax(np.minimum(np.ptp(a, axis=1), np.ptp(b, axis=1)))
    neg.append(i) if np.sign(a[j, np.argmax(abs(a[j]))]) != np.sign(b[j, np.argmax(abs(b[j]))]) else None
p['neighbor_reference'] = p.index.isin(neg)
negcc = p.loc[p.neighbor_reference, 'waveform_cc']
neg95 = negcc.quantile(0.95)
assert len(neg) > 0
p['adequate_independent_templates'] = p[['template_a_n', 'template_b_n']].min(axis=1) >= 10
p['reliable_halves'] = (p[['half_early_n_a', 'half_early_n_b', 'half_late_n_a', 'half_late_n_b']].min(axis=1) >= 10) & (p[['half_cc_a', 'half_cc_b']].min(axis=1, skipna=False) >= pos5)
p['morph_pass'] = p.adequate_independent_templates & p.reliable_halves & p.screen_union & (p.waveform_cc >= 0.975) & (p.waveform_cc > neg95)
p['dip_q_all'] = false_discovery_control(p.dip_p.to_numpy())
p['dip_q_morph'] = np.nan
m = p.morph_pass
if m.any():
    p.loc[m, 'dip_q_morph'] = false_discovery_control(p.loc[m, 'dip_p'].to_numpy())
p['time_duplicate'] = (p.matched >= 10) & (p[['frac_a', 'frac_b']].max(axis=1) >= 0.5) & (p.frac_match_lag_within2_of_cc >= 0.9)
p['time_split'] = p.dip_q_morph < 0.05
p['relation'] = np.select([p.time_duplicate, p.time_split, p.morph_pass, p.matched > 0], [
    'coincident-recording evidence',
    'split-spike evidence with a central dip',
    'possible split spikes',
    'partly coincident spikes'
], 'no direct coincidence')
p['decision'] = 'insufficient evidence'
p['reason'] = ''
p['independent_electrodes_note'] = np.select(
    [p.common_contacts_count == 0, p.common_contacts_count == 1],
    ['No native contact overlap; union extracted from continuous voltage', 'One shared native contact; union extracted from continuous voltage'],
    'Compared on the union of physical contacts'
)
strong_distinct = p.adequate_independent_templates & p.reliable_halves & ~p.screen_union & (p.waveform_cc < pos5)
p.loc[strong_distinct, 'decision'] = 'retain separately'

def explain(r):
    a = []
    if r.decision == 'retain separately':
        a += ['Repeatable within groups, but cross-group signed waveforms and footprints differ']
    else:
        if not r.adequate_independent_templates:
            a += ['Fewer than ten independent events more than 3 ms from the other group']
        if not r.reliable_halves:
            a += ['Insufficient split-half samples or repeatability']
        if not r.screen_union:
            a += ['Footprints differ on shared physical coordinates']
        if r.waveform_cc < 0.975 or not np.isfinite(r.waveform_cc):
            a += ['Full-waveform correlation below 0.975 or unavailable']
        if not r.time_duplicate and (not r.time_split):
            a += ['Insufficient one-to-one coincidence or central-dip evidence']
    if r.time_duplicate:
        a += ['At least half of one train coincides near the independent-template lag']
    return '; '.join(a)
p['reason'] = [explain(r) for r in p.itertuples()]
ev = pd.read_csv(R / '05_waveforms/waveform_events.csv').merge(
    pd.read_csv(R / '06_sorting/cluster_assignments.csv'),
    on=['event_id', 'channel'],
    validate='one_to_one'
)
ev['unit_id'] = ['CH%02d_C%d' % (c, k) for (c, k) in zip(ev.channel, ev.cluster)]
main = pd.read_csv(F / 'main_spikes.csv')
pre = ev[ev.unit_id.isin(f.index)].copy()
g = {u: v.sort_values(['sample_index', 'event_id']) for (u, v) in pre.groupby('unit_id')}
ch = pd.read_csv(R / '01_input_check/channels.csv').query('include').set_index('channel')
rec = pd.read_csv(R / '01_input_check/recording_summary.csv').iloc[0]
vol = np.memmap(
    D / 'r60_run/bombcell/cache/b_preprocessed_uv.float32',
    mode='r',
    dtype='float32',
    shape=(int(rec.valid_samples), len(ch))
)

def take(t, ci):
    return np.asarray(vol[(np.asarray(t, dtype=int)[:, None] + OFF)[:, :, None], ci]).transpose(0, 2, 1)

def scores(v, template):
    a = v - v.mean(axis=2, keepdims=True)
    b = template - template.mean(axis=1, keepdims=True)
    return np.sum(a * b, axis=(1, 2)) / (np.linalg.norm(b) * np.sqrt(np.sum(a * a, axis=(1, 2))))

def event_floor(t, b, ci):
    idx = independent(t, b)
    idx = np.sort(np.random.default_rng(11).choice(idx, min(256, len(idx)), replace=False))
    w = take(t[idx], ci)
    folds = [w[::2], w[1::2]]
    v = np.r_[scores(folds[0], np.median(folds[1], axis=0)), scores(folds[1], np.median(folds[0], axis=0))]
    return float(np.quantile(v, 0.05))

def postcheck(df, ccs, ta, tb):
    t = df.sample_index.to_numpy()
    sel = np.sort(np.random.default_rng(11).choice(len(t), min(len(t), 500), replace=False))
    merged = np.median(take(t[sel], ccs), axis=0)
    ca = cc(ta, merged)[0]
    cb = cc(tb, merged)[0]
    s = int(sum(np.diff(np.sort(t)) < 90))
    return (ca, cb, s, s / len(t))

def collapse(df, links):
    available = set(df.event_id)
    adj = {}
    for (a, b) in links:
        if a in available and b in available:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    removed = {}
    keepers = set()
    for a in df.sort_values(['snr', 'event_id'], ascending=[False, True]).event_id:
        if a in removed:
            continue
        keepers.add(a)
        for b in adj.get(a, ()):
            if b not in removed and b not in keepers:
                removed[b] = a
    assert not set(removed) & set(removed.values())
    return (df[~df.event_id.isin(removed)].copy(), removed)
evidence = []
candidate_links = {}
for r in p[m & (p.time_split | p.time_duplicate)].itertuples():
    i = r.pair_id
    (ga, gb) = (g[r.unit_a], g[r.unit_b])
    (a, b) = (ga.sample_index.to_numpy(), gb.sample_index.to_numpy())
    ci = ch.index.get_indexer(chs[i][chs[i] >= 0])
    (ta, tb) = tpl[i, :, :len(ci)]
    links = []
    if r.time_duplicate:
        (ix, iy) = match(a, b)
        (lfa, lfb) = (event_floor(a, b, ci), event_floor(b, a, ci))
        (sa, sb) = (scores(take(a[ix], ci), ta), scores(take(b[iy], ci), tb))
        na = np.searchsorted(b, a[ix] + 15, 'right') - np.searchsorted(b, a[ix] - 15)
        nb = np.searchsorted(a, b[iy] + 15, 'right') - np.searchsorted(a, b[iy] - 15)
        valid = (na == 1) & (nb == 1) & (abs(b[iy] - a[ix] - r.align_b_shift_samples) <= 2) & (sa >= lfa) & (sb >= lfb)
        for (x, y, xa, xb, v) in zip(ix, iy, sa, sb, valid):
            (ea, eb) = (int(ga.event_id.iat[x]), int(gb.event_id.iat[y]))
            evidence.append([i, r.unit_a, r.unit_b, ea, eb, a[x], b[y], xa, xb, lfa, lfb, bool(v)])
            if v:
                links.append((ea, eb))
    candidate_links[i] = links
    frame = pd.concat([ga, gb])
    dm = frame[frame.event_id.isin(main.event_id)]
    for (label, source) in [('pre', frame), ('main', dm)]:
        (retained, removed) = collapse(source, links)
        (ca, cb, short, frac) = postcheck(retained, ci, ta, tb)
        for (k, v) in dict(
            drop=len(removed),
            events=len(retained),
            cc_a=ca,
            cc_b=cb,
            short=short,
            short_fraction=frac
        ).items():
            p.at[i, 'trial_' + label + '_' + k] = v
    if all((p.at[i, 'trial_' + label + '_short_fraction'] < 0.05 and min((p.at[i, 'trial_' + label + '_cc_' + side] for side in ['a', 'b'])) >= 0.975 for label in ['pre', 'main'])):
        p.at[i, 'decision'] = 'merge supported'
        p.at[i, 'reason'] = 'Independent waveforms, contacts and timing support merging; merged waveform and ISI checks pass'
    else:
        p.at[i, 'reason'] += '; merged waveform or short-interval check failed'

def components(edges):
    adj = {}
    for (a, b) in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen = set()
    for a in sorted(adj):
        if a in seen:
            continue
        group = {a}
        todo = [a]
        while todo:
            i = todo.pop()
            for k in adj[i] - group:
                group.add(k)
                todo.append(k)
        seen |= group
        yield sorted(group)
good = {(r.unit_a, r.unit_b): r.pair_id for r in p[p.decision == 'merge supported'].itertuples()}
groups = []
for mem in components(good):
    kk = list(itertools.combinations(mem, 2))
    if all((key in good for key in kk)) and len(mem) == 2:
        groups.append(mem)
    elif all((key in good for key in kk)):
        links = [x for key in kk for x in candidate_links[good[key]]]
        allch = np.unique(np.concatenate([chs[good[key]][chs[good[key]] >= 0] for key in kk]))
        ci = ch.index.get_indexer(allch)
        source = pd.concat([g[u] for u in mem])
        passed = True
        for ss in [source, source[source.event_id.isin(main.event_id)]]:
            (kept, _) = collapse(ss, links)
            joint = np.median(take(kept.sample_index.values[:500], ci), axis=0)
            passed &= (np.diff(np.sort(kept.sample_index)) < 90).sum() / len(kept) < 0.05
            for u in mem:
                t = g[u].sample_index.values
                other = np.sort(np.concatenate([g[v].sample_index.values for v in mem if v != u]))
                s = independent(t, other)
                passed &= len(s) >= 10 and cc(np.median(take(t[s[:128]], ci), axis=0), joint)[0] >= 0.975
        if passed:
            groups.append(mem)
        else:
            for key in kk:
                p.loc[good[key], ['decision', 'reason']] = ['insufficient evidence', 'The full proposed group failed waveform or short-interval checks']
    else:
        for (a, b) in kk:
            if (a, b) in good:
                p.loc[good[a, b], ['decision', 'reason']] = ['insufficient evidence', 'The full component lacks direct evidence; retain original identities']
pd.DataFrame(evidence, columns=[
    'pair_id',
    'unit_a',
    'unit_b',
    'event_a',
    'event_b',
    'sample_a',
    'sample_b',
    'observed_cc_a',
    'observed_cc_b',
    'heldout_floor_a',
    'heldout_floor_b',
    'direct_duplicate_evidence'
]).to_csv(O / 'event_pair_audit.csv', index=False)
unit_to = {u: u for u in f.index}
drops = {}
predrops = {}
for mem in groups:
    name = 'R60_' + '__'.join(mem)
    for u in mem:
        unit_to[u] = name
    links = [x for key in itertools.combinations(mem, 2) for x in candidate_links[good[key]]]
    source = pd.concat([g[u] for u in mem])
    (_, pr) = collapse(source, links)
    predrops.update(pr)
    (_, rr) = collapse(source[source.event_id.isin(main.event_id)], links)
    drops.update(rr)
trial = main.copy()
trial['source_unit_id'] = trial.unit_id
trial['trial_unit_id'] = trial.unit_id.map(unit_to)
trial['counted_event_id'] = [drops.get(e, e) for e in trial.event_id]
trial['counted_in_trial'] = ~trial.event_id.isin(drops)
trial.to_csv(O / 'trial_event_lineage.csv', index=False)
trial[trial.counted_in_trial].to_csv(O / 'trial_main_events.csv', index=False)
mapping = f[['channel', 'cluster', 'spikes']].copy()
mapping['prior_shared_status'] = flags.status
mapping['trial_unit_id'] = [unit_to[u] for u in mapping.index]
mapping['pre_events'] = [len(g[u]) for u in mapping.index]
mapping['pre_direct_duplicates_collapsed'] = [int(g[u].event_id.isin(predrops).sum()) for u in mapping.index]
mapping['main_duplicates_collapsed'] = trial.assign(drop=~trial.counted_in_trial).groupby('unit_id')['drop'].sum()
mapping['source_retained'] = mapping.spikes - mapping.main_duplicates_collapsed
mapping['trial_group_total'] = mapping.groupby('trial_unit_id').source_retained.transform('sum')
mapping.to_csv(O / 'unit_mapping.csv')
assert len(mapping) == 411 and mapping.source_retained.sum() == trial.counted_in_trial.sum() and trial.event_id.is_unique
assert set(trial.counted_event_id) <= set(trial[trial.counted_in_trial].event_id)
p.to_csv(O / 'pair_review.csv', index=False)
p[p.old_flag_pair | p.time_duplicate | p.morph_pass | (p.decision == 'merge supported')].sort_values(['decision', 'waveform_cc'], ascending=[False, False]).to_csv(O / 'candidate_shortlist.csv', index=False)
stats = dict(
    positive_min_cc=pos5,
    negative_footprint_p10=neg10,
    negative_cc_p95=neg95,
    positive_n=len(pos),
    negative_n=len(neg),
    groups=groups,
    main_removed=len(drops),
    pre_removed_in_merges=len(predrops),
    final_units=mapping.trial_unit_id.nunique(),
    final_events=int(trial.counted_in_trial.sum()),
    morph_pass=int(m.sum()),
    decision_counts=p.decision.value_counts().to_dict(),
    time_split=int(p.time_split.sum())
)
(O / 'decision_summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2))
print(json.dumps(stats, ensure_ascii=False, indent=2))
