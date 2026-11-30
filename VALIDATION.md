# Validation

Validated on 2026-11-29 against source commit `1a82cb9e93adb2086659cbc42ec2088ef32ab40b` and the verified historical experiment outputs.

## Changes and checks

- Both notebooks are at the root; runtime results go to `results/set11/` and `results/set12/`. Input selection still uses `SPIKE_PROJECT_DIR` and the original course reader.
- Source comparison confirmed that only cell-1 path setup changed in both notebooks. Set11 cell 8 also lost three unused diagnostics: `compare_voltage_thresholds`, `check_peak_interval`, and `plot_interval_comparison`. The other 15 Set11 cells and 16 Set12 cells are unchanged, including parameters, plot code, export names and column names.
- Removed the unused `flow` read in `cap_cases.py` and unused `freq` argument in `appendix_c.py`. Historical cap and footprint input paths are now explicit arguments/environment variables.
- Actual reruns exposed two missing definitions in the previously cleaned cap scripts: `amp = {}` and the `ccols` import. Both were restored and the commands completed. These repairs restore the original calculation; they do not alter any threshold or matching rule.
- All distributed code/text was scanned for Chinese characters and private absolute paths. Python files and every notebook cell compile. Necessary identity and input checks remain.

## Executed with verified saved inputs

| Step | Set11 | Set12 |
|---|---:|---:|
| Reader/setup cells 1–4 | 12.19 s | 12.47 s |
| Independent-sorter matching | 2.29 s | 1.97 s |
| Cell 15, both candidate and primary cohorts | 13.07 s | 0.27 s |
| Cell 16, both candidate and primary cohorts | 8.95 s | 1.06 s |

The original cell-12 numerical classification block was also executed from saved group metrics and Bombcell metrics. It reproduced Set11's 164 SU, 174 MU, 161 low-quality and 2 insufficient-event groups; Set12 reproduced 1 SU, 60 MU, 67 low-quality and 1 insufficient-event group. These are pre-deduplication classes, not the final primary cohorts.

The final cohorts reproduced 148 candidates / 99,357 spikes and 32 primary units / 14,585 spikes for Set11; Set12 reproduced 1 candidate/primary unit / 197 spikes. All numerical frequency-summary fields, per-frequency fields, classifications, candidate identities and primary identities matched the saved outputs (floating-point tolerance `1e-12`).

Primary raster/PSTH and frequency-curve PDFs have identical page drawing streams (40 pages in total). All six primary notebook summary PNGs are pixel-identical. The older Set12 candidate raster PDF uses different font/layout settings; its counts and plotted data agree, and the existing file was not replaced.

The changed supplementary entries were rerun: Appendix C, both SU+MU datasets, cap comparisons, cap waveform cases, and the footprint merge decision using saved waveform measurements. The compared numerical tables matched. All six Appendix C PNGs and six cap-case PNGs remain pixel-identical. The historical merge again yields 407 units / 91,148 spikes. Six response-property datasets and 26 summary PNGs retain the previously verified outputs because their calculation/plot scripts were unchanged.

Figure 9 now has an executable plotting entry and saved inputs. It uses the original 8 significant pairs, 41 lag bins, histogram counts, Holm p values and two shared-event highlights. The original report image is retained unchanged; the reconstructed layout is not claimed to be pixel-identical.

## Reused work

This was not a fresh end-to-end run from raw voltage. Detection, PCA/GMM, Bombcell metrics, MountainSort5 trains, wavelet/deduplication outputs and 999,999-draw pair tests were reused. Before reusing pair results, unit IDs, event IDs and sample times were checked against the regenerated primary tables. The two original cell-17 sources are unchanged. Set11 retains 8 significant pairs out of 496; Set12 has zero testable pairs.

No dependency was installed or upgraded. QC/sorting installation files are pinned to the recorded versions/source commit, but were not installed afresh during this task. The original repository and its existing untracked appendix files were not modified.

See [outputs/INDEX.md](outputs/INDEX.md) for the saved key outputs and machine-readable checks.
