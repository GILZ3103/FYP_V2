# Blink check: Biomed_SPC (REQ-M2-10)

Development check, public data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py); runs (1, 3, 5, 8, 10, 12, 14, 15).

Filters used: EEG = 50 Hz notch + 4-40 Hz band-pass + average reference.

**Verdict: PASS** (pass mark: leftover ≤ 0.10 of the blink at the eye, median over subjects, at every site).

| Site | Leftover ratio (median) | Leftover (µV) | Usual EEG, SD (µV) | Highest subject | Random moments |
|---|---|---|---|---|---|
| FC3 | 0.018 | 4.1 | 3.1 | 0.028 (S07) | 0.002 |
| FC1 | 0.011 | 2.8 | 2.4 | 0.019 (S07) | 0.002 |
| FC2 | 0.012 | 2.7 | 2.6 | 0.018 (S07) | 0.002 |
| FC4 | 0.011 | 2.5 | 2.7 | 0.039 (S07) | 0.002 |
| C5 | 0.005 | 1.4 | 4.5 | 0.011 (S07) | 0.003 |
| C3 | 0.003 | 0.8 | 2.5 | 0.005 (S08) | 0.001 |
| C1 | 0.002 | 0.5 | 1.7 | 0.006 (S07) | 0.001 |
| Cz | 0.003 | 0.7 | 1.8 | 0.008 (S07) | 0.001 |
| C2 | 0.002 | 0.6 | 1.8 | 0.005 (S07) | 0.001 |
| C4 | 0.004 | 0.9 | 2.5 | 0.006 (S08) | 0.001 |
| C6 | 0.008 | 1.8 | 3.7 | 0.011 (S05) | 0.003 |
| CP3 | 0.007 | 1.8 | 2.7 | 0.013 (S07) | 0.002 |
| CP1 | 0.006 | 1.5 | 2.1 | 0.012 (S07) | 0.001 |
| CPz | 0.007 | 1.6 | 2.3 | 0.014 (S07) | 0.001 |
| CP2 | 0.007 | 1.7 | 2.3 | 0.013 (S07) | 0.001 |
| CP4 | 0.008 | 2.1 | 2.9 | 0.013 (S07) | 0.002 |

| Subject | Blinks | Blink at the eye (µV) | Highest site ratio | Rest /min | Fixation /min | Flexion /min | Extension /min |
|---|---|---|---|---|---|---|---|
| S01 | 361 | 486 | 0.011 (FC3) | 49 | 19 | 25 | 31 |
| S02 | 375 | 320 | 0.018 (FC3) | 35 | 18 | 39 | 31 |
| S03 | 258 | 235 | 0.010 (FC4) | 48 | 24 | 8 | 14 |
| S04 | 461 | 229 | 0.012 (FC2) | 30 | 15 | 41 | 34 |
| S05 | 304 | 219 | 0.011 (FC2) | 33 | 19 | 26 | 30 |
| S06 | 266 | 207 | 0.020 (FC3) | 39 | 12 | 17 | 12 |
| S07 | 309 | 199 | 0.039 (FC4) | 28 | 21 | 23 | 19 |
| S08 | 200 | 160 | 0.023 (FC3) | 43 | 7 | 12 | 13 |
| S09 | 318 | 251 | 0.018 (FC3) | 42 | 12 | 24 | 27 |

- Sites where the average leftover blink is larger than the usual EEG (1 SD): FC3, FC1, FC2.
- Decoder windows with a blink that the artefact flags drop: 30 of 11391.
- Eye signal: EOG1 - EOG2. The README does not name the positions; the two mirror each other in all 9 subjects, as electrodes above and below one eye do.

Figures: [blink_locked_average.png](blink_locked_average.png), [leftover_per_site.png](leftover_per_site.png), [blinks_around_cue.png](blinks_around_cue.png); settings: [config_used.yaml](config_used.yaml).
