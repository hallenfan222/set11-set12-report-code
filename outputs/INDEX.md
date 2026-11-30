# Verified outputs

These tables were checked against the saved report analysis. The original group repository was not changed.

| Analysis | Set11 | Set12 |
|---|---:|---:|
| Candidate units / spikes | 148 / 99,357 | 1 / 197 |
| Primary A-union-B units / spikes | 32 / 14,585 | 1 / 197 |
| Tier A / tier B | 13 / 31 | 0 / 1 |
| Significant sound increases / suppressions | 17 / 0 | 0 / 0 |
| Significant frequency effects | 0 / 32 | 0 / 1 |
| Passing the phase criterion | 0 / 32 | 0 / 1 |
| Significant pairs / tested pairs | 8 / 496 | Not testable: 0 pairs |

## Primary and candidate results

- Set11: [primary units](set11/main_units.csv), [candidate units](set11/candidate_units.csv), [all candidate tier flags](set11/tier_units.csv), [sorter matches](set11/sorter_matches.csv), [primary frequency summary](set11/frequency_summary.csv), [per-frequency values](set11/frequency_responses.csv), [candidate frequency summary](set11/candidate_frequency_summary.csv), [pair results](set11/pair_summary.csv), [shared-event flags](set11/shared_event_flags.csv), [raster/PSTH atlas](set11/raster_psth.pdf).
- Set12: [primary units](set12/main_units.csv), [candidate units](set12/candidate_units.csv), [tier flags](set12/tier_units.csv), [sorter matches](set12/sorter_matches.csv), [frequency summary](set12/frequency_summary.csv), [per-frequency values](set12/frequency_responses.csv), [empty pair table](set12/pair_summary.csv), [raster/PSTH atlas](set12/raster_psth.pdf).

The candidate frequency summaries use their own BH correction; they must not be substituted for the primary summaries. Set11's candidate analysis has one significant frequency effect, while its 32-unit primary analysis has none.

## Report figures

- Common-baseline descriptive response outputs: [Set11 A-union-B](set11/response_properties/) and [Set12 A-union-B](set12/response_properties/). These use the unchanged response-property scripts and retain their verified output figures.
- Figure 9: [original report image](figure9/figure9_report.png), [reconstructed plot](figure9/figure9.png), [PDF](figure9/figure9.pdf), [plotted pair values](figure9/figure9_pairs.csv). The original image is unchanged. The new plotting entry reads the same counts, lags, Holm p values and shared-event flags; it is not a new pair test. Its layout is reconstructed, not claimed to be pixel-identical to the report image.

## Validation and provenance

[Execution records](validation.json), [regression checks](regression_checks.json), [input identities](input_hashes.json), [output hashes](SHA256.json), and [validation notes](../VALIDATION.md), and [repaired runtime errors](validation_repairs.txt).

The moved notebooks' reader/setup cells, numerical classification block, independent-sorter matching, and cells 15–16 were executed. Detection, PCA/GMM, Bombcell, MountainSort5, deduplication and the million-draw pair test were reused from verified inputs. Primary event IDs, unit IDs and sample times were identical before reusing pair results. Set12 is represented by a correctly headed empty pair CSV; no empty correlogram archive is included. Empty notebook execution metadata does not imply a full end-to-end rerun; the execution record states exactly what was run.
