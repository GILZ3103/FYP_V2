# Before and after filtering: simulated session (REQ-M2-09)

Development check, SIMULATED data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py).

Filters used: EEG = 50 Hz notch + 4-40 Hz band-pass + average reference; EMG = 50 Hz notch + 20-450 Hz band-pass.

| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |
|---|---|---|---|---|---|
| C3 | µV | 0.0 | 8.3 | 0.00 | 2.4 |
| biceps | µV | 0.0 | 23.5 | -0.00 | 21.7 |
| triceps | µV | -0.0 | 22.3 | 0.00 | 20.9 |

- EEG windows dropped by the artefact flags: 0 of 8626.
- 50 Hz left (limit -30 dB): EEG offline -100 dB, EEG live -100 dB, EMG offline -100 dB, EMG live -100 dB (-100 = nothing measurable).
- If the mains drifts to 49.9 Hz: EEG offline -57.4 dB, EEG live -29.0 dB, EMG offline -36.9 dB, EMG live -18.5 dB.
- Kept: C3 8-12 Hz -0.00 dB, biceps 90-110 Hz -0.00 dB (limit ±1 dB).
- Removed at C3: below 2 Hz -39 dB, above 45 Hz -23 dB.
- Live chain is later than offline by 22 ms (EEG) and 2 ms (EMG).
- Re-reference: largest mean over channels 7.2e-15 µV (should be 0).
- EEG SD per site after the filter: 1.7 to 4.7 µV (must be 1-100 µV, A34); largest value 46 µV (artefact limit 100 µV).
- Mean correlation between the 16 sites: 0.76 before the average reference, -0.06 after.
- Windows flagged: decoder 0, ERD 0.
- Window counts (measured / formula): EEG decoder 8626 / 8626, EMG decoder 8628 / 8628, EEG erd 2156 / 2156, EMG fatigue 2156 / 2156.
- Largest EEG-EMG window end difference: 1.0 ms (limit 1 ms).

| Simulated person | Largest EEG (µV) | Decoder windows flagged | EEG SD per site (µV) | C3 8-12 Hz kept (dB) | Biceps 90-110 Hz kept (dB) | Biceps median frequency, low fatigue: before / after (Hz) | high fatigue: before / after (Hz) |
|---|---|---|---|---|---|---|---|
| SIM-20261220 | 46 | 0 of 8626 | 1.7-4.7 | -0.00 | -0.00 | 53.0 / 55.0 | 41.7 / 43.6 |
| SIM-1 | 21 | 0 of 8654 | 1.7-3.9 | -0.00 | -0.00 | 52.5 / 54.5 | 38.3 / 40.3 |
| SIM-2 | 24 | 0 of 8636 | 1.8-4.2 | -0.00 | -0.00 | 52.4 / 53.8 | 38.5 / 41.3 |
| SIM-3 | 74 | 0 of 8652 | 3.7-8.1 | -0.00 | -0.00 | 50.7 / 52.3 | 37.6 / 40.0 |
| SIM-4 | 19 | 0 of 8660 | 1.7-4.0 | -0.00 | -0.00 | 40.3 / 40.7 | 28.5 / 31.7 |

Figures: [before_after_whole_run.png](before_after_whole_run.png), [spectrum_before_after.png](spectrum_before_after.png); settings: [config_used.yaml](config_used.yaml).
