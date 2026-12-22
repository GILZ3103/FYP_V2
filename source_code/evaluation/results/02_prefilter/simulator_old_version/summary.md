# Before and after filtering: simulated session (REQ-M2-09)

**Old simulator, kept for comparison (code of commit 6287f87). Current results: [../simulator/summary.md](../simulator/summary.md).**

Development check, SIMULATED data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py).

Filters used: EEG = 50 Hz notch + 4-40 Hz band-pass + average reference; EMG = 50 Hz notch + 20-450 Hz band-pass.

| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |
|---|---|---|---|---|---|
| C3 | µV | 0.0 | 9.4 | 0.00 | 8.0 |
| biceps | µV | -0.0 | 20.9 | -0.00 | 20.3 |
| triceps | µV | 0.0 | 20.9 | 0.00 | 20.4 |

- EEG windows dropped by the artefact flags: 0 of 8626.
- 50 Hz left (limit -30 dB): EEG offline -100 dB, EEG live -100 dB, EMG offline -100 dB, EMG live -100 dB (-100 = nothing measurable).
- If the mains drifts to 49.9 Hz: EEG offline -57.4 dB, EEG live -29.0 dB, EMG offline -36.9 dB, EMG live -18.5 dB.
- Kept: C3 8-12 Hz -0.00 dB, biceps 90-110 Hz -0.00 dB (limit ±1 dB).
- Removed at C3: below 2 Hz -31 dB, above 45 Hz -24 dB.
- Live chain is later than offline by 22 ms (EEG) and 1 ms (EMG).
- Re-reference: largest mean over channels 3.6e-15 µV (should be 0).
- EEG SD per site after the filter: 8.0 to 8.9 µV (must be 1-100 µV, A34); largest value 42 µV (artefact limit 100 µV).
- Windows flagged: decoder 0, ERD 0.
- Window counts (measured / formula): EEG decoder 8626 / 8626, EMG decoder 8628 / 8628, EEG erd 2156 / 2156, EMG fatigue 2156 / 2156.
- Largest EEG-EMG window end difference: 1.0 ms (limit 1 ms).

| True fatigue level | Active biceps windows | Median frequency before (Hz) | after (Hz) |
|---|---|---|---|
| low | 170 | 88.0 | 89.9 |
| moderate | 167 | 71.6 | 74.1 |
| high | 97 | 63.9 | 66.5 |

Figures: [before_after_whole_run.png](before_after_whole_run.png), [spectrum_before_after.png](spectrum_before_after.png); settings: [config_used.yaml](config_used.yaml).
