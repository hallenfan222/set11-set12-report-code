import argparse
import ast
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import false_discovery_control, rankdata
from shared import screen

def functions(code, names, state):
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(ast.get_source_segment(code, node), state)

def run(dataset, archive, out, pairs):
    repo = Path(__file__).resolve().parents[1]
    root = repo if dataset == 11 else repo / 'set12'
    source = archive if dataset == 11 else archive / 'set12'
    results = source / 'results'
    cells = json.loads((root / f'set{dataset}_analysis.ipynb').read_text())['cells']
    code = [''.join(c['source']) for c in cells]
    units = pd.read_csv(results / '07_quality/unit_summary.csv')
    spikes = pd.read_csv(results / '07_quality/spike_times.csv')
    keep = units.quality_label.isin(['single_unit', 'multi_unit']) & units.events_after_dedup.ge(34) & units.duplicate_flagged_events.eq(0)
    selected = units.loc[keep, ['unit_id', 'channel', 'cluster', 'events_after_dedup']]
    events = spikes.loc[spikes.unit_id.isin(selected.unit_id)].copy()
    assert events.event_id.is_unique and (not events.duplicate_review_flag.any())
    pd.testing.assert_series_equal(
        events.groupby('unit_id').size().sort_index(),
        selected.set_index('unit_id').events_after_dedup.sort_index(),
        check_names=False
    )
    qc = pd.read_csv(results / 'numeric_qc/metrics.csv')
    thresholds = pd.read_csv(results / '03_peak_detection/thresholds.csv')
    ratios = selected.merge(
        qc[['channel', 'cluster', 'amplitude_median']],
        on=['channel', 'cluster'],
        validate='one_to_one'
    )
    ratios = ratios.merge(thresholds[['channel', 'threshold_uv']], on='channel', validate='many_to_one')
    ratios['amplitude_ratio'] = ratios.amplitude_median.abs() / ratios.threshold_uv
    assert ratios.amplitude_ratio.notna().all()
    tiers = ratios[['unit_id', 'amplitude_ratio']].copy()
    tiers['in_mua_B'] = tiers.amplitude_ratio.ge(2)
    tiers['in_A'] = 'no'
    tiers['in_B'] = np.where(tiers.in_mua_B, 'yes', 'no')
    record = pd.read_csv(results / '01_input_check/recording_summary.csv').iloc[0]
    trials = pd.read_csv(results / '08_sound_response/sound_trials.csv')
    audit = json.loads((results / '09_frequency_response/stimulus_audit.json').read_text())
    fs = int(record.sample_rate_hz)
    assert fs == 30000 and trials.duration_ms.eq(200).all()
    out.mkdir(parents=True, exist_ok=True)
    pd.read_csv(results / 'parameters.csv').to_csv(out / 'parameters.csv', index=False)
    state = dict(
        np=np,
        pd=pd,
        plt=plt,
        Path=Path,
        json=json,
        PdfPages=PdfPages,
        false_discovery_control=false_discovery_control,
        rankdata=rankdata,
        RESULTS_DIR=out,
        INPUT_RESULTS=results / '01_input_check',
        trials=trials,
        fs=fs,
        recording=record,
        audit=audit,
        onsets=trials.onset_sample.to_numpy(),
        edges=np.arange(-200, 301, 10) * fs // 1000
    )
    functions(code[3], {'save_parameters'}, state)
    functions(code[14], {'sound_responses'}, state)
    functions(code[15], {'paired_signed_rank', 'frequency_analysis', 'plot_frequency'}, state)
    start = code[15].index('ordered = trials.sort_values')
    end = code[15].index('def frequency_analysis', start)
    exec(code[15][start:end], state)
    for (name, ids) in [('MUA_all', set(tiers.unit_id)), ('MUA_B', set(tiers.loc[tiers.in_mua_B, 'unit_id']))]:
        folder = out / name
        selection = folder / 'main_selection'
        selection.mkdir(parents=True, exist_ok=True)
        chosen = events.loc[events.unit_id.isin(ids)]
        chosen.to_csv(selection / 'main_spikes.csv', index=False)
        tiers.loc[tiers.unit_id.isin(ids)].to_csv(selection / 'tier_units.csv', index=False)
        state['sound_responses'](selection, folder)
        state['frequency_analysis'](selection, folder)
        screen(chosen).to_csv(folder / 'shared_event_flags.csv', index=False)
    if pairs:
        folder = out / 'MUA_B'
        pd.read_csv(out / 'parameters.csv').to_csv(folder / 'parameters.csv', index=False)
        state['RESULTS_DIR'] = folder
        state['MAIN_SPIKES'] = folder / 'main_selection/main_spikes.csv'
        independent = folder / 'independent_sorting'
        independent.mkdir(exist_ok=True)
        pd.DataFrame(columns=['unit_id']).to_csv(independent / 'matches.csv', index=False)
        n = int(tiers.in_mua_B.sum())
        draws = 999999 if n * (n - 1) // 2 <= 3000 else 99999
        exec(code[16].replace('draws = 999999', f'draws = {draws}'), state)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', type=int, choices=[11, 12])
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pairs', action='store_true')
    a = p.parse_args()
    run(a.dataset, a.archive, a.out, a.pairs)
