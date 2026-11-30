# Validation

Prepared on 2026-11-29 from source commit `1a82cb9e93adb2086659cbc42ec2088ef32ab40b` and the recorded local experiment scripts.

- The source cells of both notebooks are identical to that commit; only empty execution/output metadata was normalized.
- All Python files compile. The code, notebook sources and configuration files contain no Chinese characters, type annotations, or long explanatory docstrings. Required exported provenance text remains in English.
- Six response-property and six frequency-detail tables were recomputed from saved spikes/TTL information. All numeric columns matched the archived tables at `rtol=atol=1e-12`; the only changed descriptive text was the English `undefined` label.
- All 26 response-summary PNGs and all six Appendix C PNGs were pixel-identical to the final archived/local originals.
- The four SU+MU frequency analyses reproduced the saved numerical summaries: Set11 314 groups/172,605 events and 45/21,525; Set12 58/5,519 and 4/812. Thirty-four numeric fields per Set11 table and thirty-four/thirty-five per Set12 table matched. No interval-jitter rerun was needed for these checks.
- The eight 411/407-unit sorter comparisons, the eight cap-8/cap-5 comparisons, consensus, coverage, event-lineage and noise calculations ran from saved inputs. Thirty-five corresponding CSVs matched numerically; all six cap-case PNGs were pixel-identical.
- Reusing saved footprint measurements reproduced the four historical merges, 407 trial units and 91,148 retained events.
- Shared-event filtering reproduced two flagged units. Removing those endpoints and recalculating Holm on the original p values gave 435 pairs, of which five were significant.

Cleanup removed comments/docstrings/type hints, unused imports/variables, repeated helper implementations, interrupted-run checkpoints and machine-specific path constants. Necessary event identity, waveform alignment, input-signature and time-axis checks remain. New small entry points reuse notebook functions for SU+MU analyses and prepare cap-specific notebook copies. The shared-event sensitivity entry exposes the calculation described in the report.

This validation does not claim a fresh end-to-end rerun from raw voltage. Detection, GMM fitting, Bombcell, MountainSort5, original wavelet calibration and million-draw pair tests were not rerun while curating this repository. Their recorded code and parameters are preserved; external data and the correct environment remain necessary.
