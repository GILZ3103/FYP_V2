# EEG features on the simulator (calibration block)

Development check, SIMULATED data: proves the code, not the method. Made by [eeg_feature_checks.py](../../../eeg_feature_checks.py); settings: [config_used.yaml](config_used.yaml).

9 bands, 2 CSP filters per end and 8 features are provisional.

The filter order must not be chosen on the simulator. This table informs the Sponsor; it does not decide. Nothing was tuned to improve a score.

Each seed is a different simulated person. Accuracy is per 500 ms window, pooled over 5 time-ordered trial-wise splits (StratifiedKFold, no shuffle); CSP, selection and a linear classifier (LDA, one per class model; M5 will use the SVM) are refitted inside each split. Flexion vs extension is fitted on those two classes only. Shared = features of the 8 that two splits have in common, mean over split pairs and class models (chance 1.8, caution below 4).


| Person | Bank order | 3 classes (chance 33 %) | Flexion vs extension (chance 50 %) | Shared of 8, 3-class | Shared of 8, 2-class | Trials lost to flags | Cue windows used | Cue windows flagged |
|---|---|---|---|---|---|---|---|---|
| SIM-0 | 4 | 40.4% | 50.4% | 3.4 | 2.5 | 0 of 40 | 800 | 0 |
| SIM-0 | 2 | 43.4% | 52.5% | 3.5 | 2.4 | 0 of 40 | 800 | 0 |
| SIM-1 | 4 | 39.4% | 55.0% | 2.6 | 4.0 | 0 of 40 | 802 | 0 |
| SIM-1 | 2 | 43.4% | 56.7% | 2.6 | 3.3 | 0 of 40 | 802 | 0 |
| SIM-2 | 4 | 35.5% | 55.6% | 2.7 | 2.6 | 0 of 40 | 800 | 0 |
| SIM-2 | 2 | 33.0% | 56.0% | 2.8 | 3.5 | 0 of 40 | 800 | 0 |
| SIM-3 | 4 | 36.8% | 49.0% | 2.5 | 2.5 | 0 of 40 | 800 | 0 |
| SIM-3 | 2 | 43.2% | 55.0% | 3.2 | 2.4 | 0 of 40 | 800 | 0 |
| SIM-4 | 4 | 33.1% | 44.8% | 3.3 | 1.8 | 0 of 40 | 800 | 0 |
| SIM-4 | 2 | 33.0% | 39.2% | 3.2 | 2.3 | 0 of 40 | 800 | 0 |

## Selected features per band, three-class models (mean count of the 8)

| Person | Bank order | 4-8 | 8-12 | 12-16 | 16-20 | 20-24 | 24-28 | 28-32 | 32-36 | 36-40 |
|---|---|---|---|---|---|---|---|---|---|---|
| SIM-0 | 4 | 0.7 | 1.3 | 1.3 | 0.2 | 1.1 | 1.1 | 0.9 | 0.6 | 0.7 |
| SIM-0 | 2 | 0.9 | 1.3 | 1.4 | 0.5 | 0.7 | 1.3 | 0.7 | 0.5 | 0.7 |
| SIM-1 | 4 | 0.7 | 1.3 | 0.9 | 0.9 | 0.8 | 1.1 | 0.9 | 0.7 | 0.7 |
| SIM-1 | 2 | 0.8 | 1.1 | 1.0 | 0.9 | 0.7 | 0.9 | 1.1 | 0.9 | 0.7 |
| SIM-2 | 4 | 0.9 | 1.1 | 0.6 | 0.9 | 0.8 | 0.9 | 0.9 | 0.7 | 1.1 |
| SIM-2 | 2 | 0.9 | 1.2 | 0.6 | 1.0 | 0.9 | 1.0 | 0.7 | 0.5 | 1.1 |
| SIM-3 | 4 | 1.3 | 0.8 | 0.6 | 0.7 | 0.4 | 0.7 | 1.7 | 1.2 | 0.7 |
| SIM-3 | 2 | 1.1 | 0.9 | 0.8 | 0.9 | 0.3 | 0.7 | 1.5 | 1.3 | 0.5 |
| SIM-4 | 4 | 0.7 | 0.9 | 0.9 | 1.0 | 1.2 | 0.8 | 1.5 | 0.5 | 0.4 |
| SIM-4 | 2 | 0.7 | 0.9 | 1.1 | 1.0 | 1.3 | 0.5 | 1.6 | 0.5 | 0.5 |

