# EEG features on Biomed_SPC, flexion vs extension

Development check, public data: proves the code, not the method. Made by [eeg_feature_checks.py](../../../eeg_feature_checks.py); settings: [config_used.yaml](config_used.yaml).

9 bands, 2 CSP filters per end and 8 features are provisional.

The filter order must not be chosen on the simulator. This table informs the Sponsor; it does not decide. Nothing was tuned to improve a score.

Real movement of one arm, runs (1, 3, 5, 8, 10, 12, 14, 15) (active and resistive, without SMR); the data has no rest cue. EEG is recorded at 250 Hz and resampled to 500 Hz first (offline-only step). Accuracy is per 500 ms window inside the 3 s cue, 2 classes, chance 50 %, pooled over 5 splits that keep whole trials together in time order (StratifiedKFold, no shuffle); LDA as the classifier. Shared = features of the 8 that two splits have in common (chance 1.8, caution below 4).


| Person | Bank order | Flexion vs extension (chance 50 %) | Shared of 8 | Trials lost to flags | Cue windows used | Cue windows flagged |
|---|---|---|---|---|---|---|
| S01 | 4 | 50.7% | 1.6 | 0 of 112 | 2241 | 0 |
| S01 | 2 | 48.6% | 2.1 | 0 of 112 | 2241 | 0 |
| S02 | 4 | 51.2% | 2.5 | 0 of 112 | 2240 | 2 |
| S02 | 2 | 53.0% | 2.5 | 0 of 112 | 2240 | 2 |
| S03 | 4 | 51.8% | 3.0 | 0 of 112 | 2245 | 0 |
| S03 | 2 | 51.4% | 2.7 | 0 of 112 | 2245 | 0 |
| S04 | 4 | 46.2% | 3.6 | 0 of 112 | 2240 | 0 |
| S04 | 2 | 45.8% | 2.4 | 0 of 112 | 2240 | 0 |
| S05 | 4 | 55.5% | 2.1 | 0 of 112 | 2243 | 0 |
| S05 | 2 | 52.5% | 1.9 | 0 of 112 | 2243 | 0 |
| S06 | 4 | 52.8% | 2.0 | 0 of 112 | 2235 | 5 |
| S06 | 2 | 53.6% | 2.9 | 0 of 112 | 2235 | 5 |
| S07 | 4 | 53.4% | 2.2 | 0 of 112 | 2243 | 0 |
| S07 | 2 | 51.4% | 2.5 | 0 of 112 | 2243 | 0 |
| S08 | 4 | 52.2% | 3.1 | 0 of 112 | 2241 | 0 |
| S08 | 2 | 55.7% | 2.7 | 0 of 112 | 2241 | 0 |
| S09 | 4 | 52.3% | 3.2 | 0 of 112 | 2240 | 0 |
| S09 | 2 | 52.5% | 2.6 | 0 of 112 | 2240 | 0 |
| median of 9 | 4 | 52.2% |  |  |  |  |
| median of 9 | 2 | 52.5% |  |  |  |  |

## Selected features per band (mean count of the 8)

| Person | Bank order | 4-8 | 8-12 | 12-16 | 16-20 | 20-24 | 24-28 | 28-32 | 32-36 | 36-40 |
|---|---|---|---|---|---|---|---|---|---|---|
| S01 | 4 | 0.8 | 1.4 | 1.8 | 0.8 | 0.8 | 0.6 | 0.4 | 1.0 | 0.4 |
| S01 | 2 | 0.4 | 0.6 | 1.6 | 1.2 | 0.2 | 1.0 | 1.4 | 0.8 | 0.8 |
| S02 | 4 | 1.2 | 1.8 | 1.6 | 0.2 | 0.8 | 0.4 | 0.4 | 1.0 | 0.6 |
| S02 | 2 | 1.4 | 1.0 | 1.6 | 1.2 | 0.8 | 0.4 | 0.0 | 1.0 | 0.6 |
| S03 | 4 | 1.2 | 0.6 | 0.2 | 1.8 | 0.6 | 0.6 | 1.0 | 1.6 | 0.4 |
| S03 | 2 | 0.4 | 0.4 | 1.0 | 1.0 | 0.8 | 0.8 | 1.2 | 1.0 | 1.4 |
| S04 | 4 | 1.2 | 0.4 | 0.8 | 1.2 | 1.4 | 0.2 | 1.0 | 1.4 | 0.4 |
| S04 | 2 | 1.2 | 0.4 | 0.6 | 2.0 | 0.8 | 0.8 | 0.8 | 0.6 | 0.8 |
| S05 | 4 | 0.6 | 0.4 | 0.4 | 1.0 | 0.6 | 1.6 | 1.2 | 1.2 | 1.0 |
| S05 | 2 | 0.2 | 0.8 | 0.6 | 1.0 | 0.8 | 1.2 | 1.8 | 0.8 | 0.8 |
| S06 | 4 | 1.0 | 0.6 | 1.0 | 0.8 | 0.2 | 1.4 | 1.0 | 0.6 | 1.4 |
| S06 | 2 | 1.0 | 0.6 | 1.6 | 0.6 | 0.4 | 0.4 | 1.4 | 0.8 | 1.2 |
| S07 | 4 | 0.4 | 1.2 | 0.4 | 1.4 | 0.2 | 0.2 | 1.2 | 2.2 | 0.8 |
| S07 | 2 | 1.0 | 1.6 | 1.2 | 0.8 | 0.6 | 0.0 | 1.0 | 0.2 | 1.6 |
| S08 | 4 | 2.2 | 1.2 | 0.8 | 0.8 | 0.4 | 1.2 | 0.2 | 0.4 | 0.8 |
| S08 | 2 | 1.8 | 0.6 | 1.2 | 1.0 | 0.6 | 0.8 | 0.8 | 0.2 | 1.0 |
| S09 | 4 | 0.4 | 0.8 | 1.6 | 0.8 | 0.6 | 1.8 | 1.2 | 0.8 | 0.0 |
| S09 | 2 | 1.2 | 1.0 | 1.8 | 1.2 | 0.6 | 1.2 | 0.8 | 0.2 | 0.0 |

