# Blink leftover on the causal (past samples only) path (REQ-M4-09)

Development check, public data: proves the code, not the method. Made by [eeg_feature_checks.py](../../../eeg_feature_checks.py); settings: [config_used.yaml](config_used.yaml).

9 bands, 2 CSP filters per end and 8 features are provisional.

Biomed_SPC, 9 subjects with at least 20 blinks, runs (1, 3, 5, 8, 10, 12, 14, 15). Same measurement as M2 (REQ-M2-10); EEG pre-filter in causal mode.
The causal filters delay the leftover, so the verdict uses the peak search window (-0.2, 0.8) s (M2 used (-0.2, 0.3) s) and epochs of [-0.5, 1.0] s.

**Verdict: PASS** (leftover ≤ 0.10 of the blink at the eye, median over subjects, at every site). Highest site median 0.020.


| Site | Ratio (-0.2, 0.8) s (verdict) | Ratio (-0.2, 0.3) s | Ratio (-0.5, 1.0) s | Random moments | Median peak time (ms) | Highest subject |
|---|---|---|---|---|---|---|
| FC3 | 0.020 | 0.020 | 0.020 | 0.002 | +30 | 0.027 |
| FC1 | 0.012 | 0.012 | 0.012 | 0.002 | +28 | 0.019 |
| FC2 | 0.013 | 0.013 | 0.013 | 0.002 | +28 | 0.017 |
| FC4 | 0.012 | 0.012 | 0.012 | 0.002 | +26 | 0.039 |
| C5 | 0.006 | 0.006 | 0.006 | 0.003 | +136 | 0.012 |
| C3 | 0.003 | 0.003 | 0.003 | 0.002 | +218 | 0.005 |
| C1 | 0.002 | 0.002 | 0.002 | 0.001 | +70 | 0.005 |
| Cz | 0.003 | 0.003 | 0.003 | 0.002 | +92 | 0.009 |
| C2 | 0.003 | 0.003 | 0.003 | 0.001 | +90 | 0.007 |
| C4 | 0.004 | 0.004 | 0.004 | 0.001 | +124 | 0.006 |
| C6 | 0.009 | 0.009 | 0.009 | 0.002 | +128 | 0.012 |
| CP3 | 0.008 | 0.008 | 0.008 | 0.002 | +98 | 0.013 |
| CP1 | 0.007 | 0.007 | 0.007 | 0.002 | +34 | 0.012 |
| CPz | 0.008 | 0.008 | 0.008 | 0.002 | +24 | 0.014 |
| CP2 | 0.007 | 0.007 | 0.007 | 0.001 | +28 | 0.013 |
| CP4 | 0.009 | 0.009 | 0.009 | 0.002 | +108 | 0.015 |


| Subject | Blinks | Highest site ratio |
|---|---|---|
| S01 | 359 | 0.012 (FC3) |
| S02 | 374 | 0.020 (FC3) |
| S03 | 255 | 0.012 (FC4) |
| S04 | 458 | 0.012 (FC2) |
| S05 | 300 | 0.013 (FC2) |
| S06 | 264 | 0.021 (FC3) |
| S07 | 307 | 0.039 (FC4) |
| S08 | 198 | 0.027 (FC3) |
| S09 | 317 | 0.020 (FC3) |

- Blinks inside the first 1.5 s of a run (filters still settling) are not removed from this measurement.
