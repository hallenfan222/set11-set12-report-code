from collections import Counter
import csv
import io
import math
from pathlib import Path
(F1, F2) = (300, 6000)
FRMS = math.sqrt((F2 ** 3 - F1 ** 3) / (3 * (F2 - F1)))
K_VALUES = (4.0, 4.5, 5.0)

def csv_text(rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()

def read_table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def evaluate(name, root, relative):
    inputs = root / relative
    base = inputs / '03_peak_detection'
    (rec,) = read_table(inputs / '01_input_check/recording_summary.csv')
    (fs, duration, samples) = (
        float(rec['sample_rate_hz']),
        float(rec['duration_seconds']),
        int(rec['valid_samples'])
    )
    assert math.isclose(duration, samples / fs, rel_tol=1e-12) and fs == 30000
    th = read_table(base / 'thresholds.csv')
    channels = {int(x['channel']): x for x in th}
    active = {int(x['channel']) for x in read_table(inputs / '01_input_check/channels.csv') if x['include'].lower() == 'true'}
    assert len(channels) == len(th) == int(rec['connected_channels']) and set(channels) == active
    for x in th:
        sigma = float(x['noise_scale_uv'])
        assert math.isfinite(sigma) and sigma > 0 and (float(x['multiplier']) == 4.5)
        assert math.isclose(4.5 * sigma, float(x['threshold_uv']), rel_tol=1e-09)
        assert int(x['minimum_same_polarity_interval_samples']) / fs == 0.001
    (counts, ids) = (Counter(), set())
    with (base / 'candidate_peaks.csv').open(newline='') as stream:
        for x in csv.DictReader(stream):
            (c, peak_id, polarity) = (int(x['channel']), int(x['peak_id']), x['polarity'])
            assert c in channels and polarity in ('negative', 'positive') and (0 <= int(x['sample_index']) < samples)
            assert math.isclose(float(x['threshold_uv']), float(channels[c]['threshold_uv']), rel_tol=1e-06)
            assert peak_id not in ids
            ids.add(peak_id)
            counts[c, polarity] += 1
    observed = sum(counts.values())
    assert observed == len(ids)

    def channel_row(c):
        total = c is None
        check_ch = sorted(channels) if total else [c]
        pos = sum((counts[j, 'positive'] for j in check_ch))
        neg = sum((counts[j, 'negative'] for j in check_ch))
        ex = len(check_ch) * 2 * duration * FRMS * math.exp(-4.5 ** 2 / 2)
        return dict(
            dataset=name,
            channel='ALL' if total else c,
            channel_count=len(check_ch),
            duration_s=duration,
            noise_scale_uv=None if total else channels[c]['noise_scale_uv'],
            threshold_uv=None if total else channels[c]['threshold_uv'],
            threshold_multiplier=4.5,
            expected_noise_crossings=ex,
            observed_positive_peaks=pos,
            observed_negative_peaks=neg,
            observed_peaks=pos + neg,
            expected_over_observed=ex / (pos + neg) if pos + neg else None
        )
    channel_rows = [channel_row(c) for c in sorted(channels)] + [channel_row(None)]
    sens = []
    for k in K_VALUES:
        rate = FRMS * math.exp(-k ** 2 / 2)
        expected = 2 * rate * duration
        total = expected * len(th)
        sens.append(dict(
            dataset=name,
            k=k,
            channel_count=len(th),
            duration_s=duration,
            f1_hz=F1,
            f2_hz=F2,
            f_rms_hz=FRMS,
            one_polarity_rate_per_s=rate,
            expected_both_polarities_per_channel=expected,
            expected_both_polarities_all_channels=total,
            observed_peaks_at_this_k=observed if k == 4.5 else None,
            expected_over_observed_at_this_k=total / observed if k == 4.5 else None
        ))
    return (channel_rows, sens)
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['11', '12'])
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sub = Path('results') if a.dataset == '11' else Path('set12/results')
    (rows, sensitivity) = evaluate('Set' + a.dataset, a.run, sub)
    (a.out / 'diag5_expected_noise_crossings.csv').write_text(csv_text(rows))
    (a.out / 'diag5_threshold_sensitivity.csv').write_text(csv_text(sensitivity))
