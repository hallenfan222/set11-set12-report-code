import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import spikeinterface.full as si
from selection import fingerprint, train_signature

def sorting(frame, fs):
    trains = {key: np.sort(g.sample_index.to_numpy(np.int64)) for (key, g) in frame.groupby('unit_id')}
    return si.NumpySorting.from_unit_dict(trains, fs)

def compare(root):
    results = root / 'results'
    independent = results / 'independent_sorting'
    candidates = pd.read_csv(results / 'candidate_selection/main_spikes.csv')
    fs = int(pd.read_csv(results / '01_input_check/recording_summary.csv').sample_rate_hz.item())
    n = int(pd.read_csv(results / '01_input_check/recording_summary.csv').valid_samples.item())
    gmm = sorting(candidates, fs)
    tags = ['default', 'nofilter'] if root.name == 'set12' else ['local', 'nov02', 'default', 'nofilter']
    matches = []
    hashes = {}
    for tag in tags:
        path = independent / f'spikes_{tag}.csv'
        reference = pd.read_csv(path)
        assert reference.sample_index.between(0, n - 1).all()
        hashes[path.name] = fingerprint(path)
        comp = si.compare_two_sorters(
            gmm,
            sorting(reference, fs),
            sorting1_name='GMM',
            sorting2_name=tag,
            delta_time=0.4,
            match_score=0.5
        )
        for (unit, partner) in comp.hungarian_match_12.items():
            if partner != -1:
                matches.append((
                    tag,
                    unit,
                    partner,
                    comp.agreement_scores.loc[unit, partner],
                    comp.match_event_count.loc[unit, partner]
                ))
    target = independent / 'matches.csv'
    pd.DataFrame(matches, columns=['run', 'unit_id', 'ms5_unit_id', 'score', 'matched_spikes']).to_csv(target, index=False)
    metadata = dict(
        candidate_trains_sha256=train_signature(candidates),
        sorter_trains=hashes,
        matches_sha256=fingerprint(target),
        sorting_signature=fingerprint(results / '06_sorting/cluster_assignments.csv'),
        delta_time_ms=0.4,
        match_score=0.5,
        matching='Hungarian',
        sample_zero='first valid hardware sample'
    )
    (independent / 'input_identity.json').write_text(json.dumps(metadata, indent=2) + '\n')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare candidate units with saved sorter spike trains.')
    parser.add_argument('dataset', choices=['11', '12'])
    dataset = parser.parse_args().dataset
    root = Path(__file__).resolve().parents[1]
    compare(root if dataset == '11' else root / 'set12')
