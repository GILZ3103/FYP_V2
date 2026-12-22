# Before and after filtering: Kueper AA56D multi_set1

Development check, public data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py).

Filters used: EEG = 50 Hz notch + 4-40 Hz band-pass + average reference; EMG = 50 Hz notch + 20-450 Hz band-pass.

| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |
|---|---|---|---|---|---|
| C3 | µV | 1,904.6 | 566.8 | -0.00 | 2.1 |
| biceps | µV | -1,591.7 | 707.3 | -0.00 | 8.4 |
| triceps | µV | 16,950.8 | 270.3 | 0.00 | 18.7 |

- EEG windows dropped by the artefact flags: 0 of 2286.

Figures: [before_after_whole_run.png](before_after_whole_run.png); settings: [config_used.yaml](config_used.yaml).
