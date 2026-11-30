# Set11 and Set12 report code

Code for the electrophysiology project report: the two analysis notebooks, their required helpers, and the scripts behind the reported comparisons and response figures. Start with the notebooks and use the table below to locate a particular result.

This is a compact code collection, not a new analysis or a replacement for the [group archive](https://github.com/jaxjzjz/set11-spike-sorting-reanalysis). It includes small, verified output tables and report plots in [outputs/](outputs/INDEX.md), but no recordings or waveform caches. The source snapshot is `1a82cb9e93adb2086659cbc42ec2088ef32ab40b`, with the final local Appendix C plotting code and historical experiment scripts listed in [SOURCES.json](SOURCES.json). Access to the private archive and course data must be arranged separately.

## Code map

| Report content | Code |
|---|---|
| Set11: preprocessing, detection, R60 merging, PCA/GMM, quality review, deduplication, sound/frequency/phase analysis and pair correlations | [set11_analysis.ipynb](set11_analysis.ipynb) |
| Set12: the corresponding analysis, including its wavelet calibration | [set12_analysis.ipynb](set12_analysis.ipynb) |
| Numerical review and candidate/A/B selection | [workflow/selection.py](workflow/selection.py), [workflow/make_numeric_review.py](workflow/make_numeric_review.py) |
| Bombcell adapter and independent MountainSort5 runs | [workflow/qc_adapter.py](workflow/qc_adapter.py), [workflow/rebuild.py](workflow/rebuild.py) |
| Hungarian matching for tier A | [workflow/compare_sorters.py](workflow/compare_sorters.py) |
| Common-baseline response curves, peak amplitude intervals, response spans and VS summaries (Figures 4–8) | [report/response.py](report/response.py), [report/plots.py](report/plots.py) |
| Final Appendix C curves, including all tied maxima | [report/appendix_c.py](report/appendix_c.py) |
| Four MountainSort5 runs, 411/407-unit comparisons and consensus | [report/sorter_runs.py](report/sorter_runs.py) |
| GMM cap 5/8/30 comparison, event lineage and waveform cases (Tables 1/4; Figure 2) | [report/gmm_caps.py](report/gmm_caps.py), [report/cap_compare.py](report/cap_compare.py), [report/cap_cases.py](report/cap_cases.py) |
| Raster/PSTH (Figure 3) | Notebook cell 15 |
| Eight significant pair correlograms (Figure 9) | [report/figure9.py](report/figure9.py) |
| Historical 411-to-407 footprint/independent-template experiment | [report/footprint.py](report/footprint.py), [report/merge_groups.py](report/merge_groups.py) |
| Historical Set11 wavelet threshold calibration | [report/wavelet_calibration.py](report/wavelet_calibration.py) |
| Rice noise-crossing estimate | [report/noise.py](report/noise.py) |
| Shared-spike flags and the 30-unit sensitivity analysis | [report/shared.py](report/shared.py) |
| SU+MU supplementary cohorts and tests | [report/activity.py](report/activity.py) |

## Main analysis

Use Python 3.11. Install the notebook/report dependencies in a separate environment:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name set11-set12 --display-name "Set11 and Set12"
```

Select that kernel for both notebooks. For the optional full rebuild, use separate QC and sorting environments:

```sh
python3.11 -m venv .qc_env
.qc_env/bin/python -m pip install -r requirements-qc.txt
python3.11 -m venv .si_env
.si_env/bin/python -m pip install -r requirements-sorting.txt
```

Run `workflow/rebuild.py DATASET qc` with `.qc_env/bin/python`; run `workflow/rebuild.py DATASET mountain`, `workflow/compare_sorters.py`, `report/sorter_runs.py`, `report/cap_compare.py` and `report/cap_cases.py` with `.si_env/bin/python`. The other report scripts use `.venv/bin/python`. Bombcell is pinned to the recorded 0.93 source commit, SpikeInterface to 0.106.0, and MountainSort5 to 0.5.10. Git is required to install the pinned Bombcell source. No packages were installed or upgraded for this validation.

The recorded QC environment is in [workflow/config/environment.json](workflow/config/environment.json); its Bombcell source commit and parameter files are retained. Independent sorting used SpikeInterface 0.106.0 and MountainSort5 0.5.10 in a separate environment. The three contributed Set11 runs used SpikeInterface 0.105.4; their MountainSort5 version was not supplied.

Set `SPIKE_PROJECT_DIR` to the course-data directory containing:

```text
02_raw_data/Set 11/
02_raw_data/Set 12/
01_original_submissions/analysis-tools/NeuroData/Python3/OpenEphys.py
```

The notebooks retain the original data reader. The course-supplied reader and restricted input files are not redistributed here. Open either notebook from the repository root. Outputs are separate: `results/set11/` and `results/set12/`.

1. Run notebook cells 1–11. In a terminal using the QC environment, run `.qc_env/bin/python workflow/rebuild.py 11 qc` (use `12` for Set12). This builds metrics for the current grouping.
2. Run cells 12–14. Start cell 15 to write `candidate_selection/`; on a fresh run it stops when independent-sorter inputs are not yet present.
3. Run `.si_env/bin/python workflow/rebuild.py 11 mountain`. For Set11, place the three contributed `spikes_nov02.csv`, `spikes_default.csv`, and `spikes_nofilter.csv` exports in `results/set11/independent_sorting/`; they are required to reconstruct the report's four-run tier A. Set12 generates its default and `filter=False` exports itself.
4. Run `.si_env/bin/python workflow/compare_sorters.py 11`, then rerun notebook cells 15–17. Use dataset `12` and `results/set12/` for Set12.

The reader/QC/sorting steps require substantial local disk space; `workflow/rebuild.py 11 qc --scratch PATH` selects a temporary workspace. A fresh sorter run may not exactly reproduce an archived run on a different dependency stack. Use the archived spike exports for an exact comparison of the reported tier assignments.

The reported candidate cohorts are 148 units/99,357 spikes for Set11 and 1 unit/197 spikes for Set12. The A-union-B cohorts are 32/14,585 and 1/197. Cells 15–16 run both the complete candidate list and A-union-B list, with separate BH correction. Cell 17 uses A-union-B only. Frequency tests use 9,999 within-repeat permutations; pair tests use 999,999 interval-jitter draws. Set12 has zero testable primary unit pairs.

## Response figures from saved results

Let `ARCHIVE` be a local checkout of the group archive, including its saved `results/`, `set12/results/`, and `comparisons/su-mu/` tables. Use a new output directory.

```sh
.venv/bin/python report/response.py "$ARCHIVE" --out response_output
.venv/bin/python report/plots.py response_output
.venv/bin/python report/appendix_c.py "$ARCHIVE" --out appendix_c_output
```

These scripts reconstruct trial counts from saved spikes and TTL trial tables, and check them against the saved frequency counts. They do not redetect or sort spikes. The six cohorts are Set11 A-union-B/MUA_B/MUA_all (32/45/314) and Set12 A-union-B/MUA_B/MUA_all (1/4/58).

The final descriptive curves subtract each unit's common baseline across all 410 pre-stimulus windows. Peak amplitude intervals use 10,000 whole-repeat bootstrap draws, seed 11, and find the maximum again in each draw. The single-unit Set12 curve also has pointwise intervals at fixed frequencies. These differ from the notebooks' seed-16 peak-location stability calculation and frequency-specific baseline curves. The saved frequency-effect p and q values are reused unchanged.

Figure 9 can be redrawn from the bundled, verified pair results, without rerunning jitter:

```sh
.venv/bin/python report/figure9.py outputs/set11/pair_summary.csv \
  outputs/set11/correlograms.npz outputs/set11/shared_event_flags.csv --out figure9_output
```

The eight pairs, histogram bins, counts, Holm p values and two near-duplicate highlights are unchanged. The original report image is retained in `outputs/figure9/figure9_report.png`; the reconstructed plotting code does not overwrite it.

## Supplementary calculations

```sh
.venv/bin/python report/activity.py 11 "$ARCHIVE" --out activity11
.venv/bin/python report/activity.py 12 "$ARCHIVE" --out activity12
# Add --pairs to run the MUA_B interval-jitter analysis.
.venv/bin/python report/shared.py "$ARCHIVE/results/main_selection/main_spikes.csv" \
  --pairs "$ARCHIVE/results/10_pair_correlations/pair_summary.csv" --out shared_output
.venv/bin/python report/noise.py 12 "$SET12_RUN" --out noise_output
```

`activity.py` reuses the notebook's functions and saved post-deduplication events. MUA_all contains both SU and MU groups with at least 34 events and no unresolved flags; MUA_B also requires amplitude/threshold >=2. Each cohort has its own BH family. Pair tests use MUA_B only: 999,999 draws for at most 3,000 pairs, otherwise 99,999. `shared.py` uses the original +/-0.5 ms, 0.5 rule and recomputes Holm over the retained original pair p values; it does not rerun jitter. `noise.py` also accepts dataset `11`; it expects the original experiment directory layout, not just the compact archive.

## Historical experiments

These entries read the original saved experiment layouts, not the bundled `outputs/` or a newly prepared cap notebook directory. The large caches remain outside this repository.

- `.si_env/bin/python report/sorter_runs.py "$R60/SI_RUN" "$FOOTPRINT" --out sorter_output` reads the local saved sorting, three contributed exports, original R60 main events, the amplitude diagnostic and the 407-unit trial mapping.
- `.si_env/bin/python report/cap_compare.py "$R60" --cap8 "$CAP8" --cap5 "$CAP5" --trial-events "$FOOTPRINT/trial_main_events.csv" --out cap_output` reads the explicitly selected cap-5/cap-8 directories, all three waveform/event mappings, and the earlier `SI_RUN/comparison/` results. Then run `.si_env/bin/python report/cap_cases.py` with the same arguments to draw the signed multi-contact template cases.
- `.venv/bin/python report/gmm_caps.py 5 --out cap5_code` prepares a separate notebook with only the GMM cap changed. It does not rerun sorting. Repeat for cap 30 as needed; the final source notebook already uses cap 8. Historical cohort counts remain tied to the recorded input signatures.
- Set `R60_RUN`, `FOOTPRINT_OUT`, `FOOTPRINT_INPUTS` (the directory with `footprint_units.csv`, `footprint_pairs.csv`, `main_spikes.csv`, `shared_r60_set11_unit_flags.csv` and `step1.json`) and `FOOTPRINT_CACHE` (the preprocessed float32 voltage file), then run `.venv/bin/python report/footprint.py` followed by `.venv/bin/python report/merge_groups.py`. The event/waveform tables are read from `R60_RUN/results/`. The input and cache paths are independent of the original experiment folder names. The 407-unit experiment is historical, not the final cap-8 cohort.
- `.venv/bin/python report/wavelet_calibration.py "$CALIBRATION_SNAPSHOT" "$SET11_DATA" --out calibration_output` reproduces the historical Set11 calibration. The snapshot must contain `retained_events.csv`, `spike_times.csv`, `peak_members.csv`, `01_input_check/` and `05_waveforms/` from that calibration run. The Set11 threshold was calibrated on the earlier R30 snapshot and then retained; applying this script to a later grouping is a different calibration. Set12's calibration remains in its notebook. Calibration labels are proxy pairs, not human-confirmed neuron identities.

The command-line paths select input/output locations; they do not select new scientific thresholds. The historical readers retain identity and time-axis checks. Consult [SOURCES.json](SOURCES.json) for exact source files and [VALIDATION.md](VALIDATION.md) for the checks completed when preparing this collection.
