# Before and after filtering: Biomed_SPC S01 run 01

Development check, public data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py).

Filters used: EEG = 50 Hz notch + 4-40 Hz band-pass + average reference; EMG = 50 Hz notch + 20-450 Hz band-pass.

| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |
|---|---|---|---|---|---|
| C3 | µV | 17,293.5 | 32.2 | -0.00 | 1.7 |
| biceps | file units | 15.9 | 378.1 | 0.00 | 196.6 |

- EEG windows dropped by the artefact flags: 0 of 964.
- Heartbeat-like spikes: 227, median interval 0.51 s.
- After 50 Hz notch + 20-450 Hz band-pass they are 19% of the time but 70% of the energy.
- With half grid minus half grid (proposal, not in the pipeline): 19% of the energy.

| Subject | Beat interval (s) | Time near beats | Energy near beats: mean | Energy near beats: difference | Flexion / fixation RMS: mean | Flexion / fixation RMS: difference |
|---|---|---|---|---|---|---|
| S01 | 0.51 | 19% | 70% | 19% | 1.2 | 1.3 |
| S02 | 0.68 | 15% | 81% | 17% | 1.6 | 3.0 |
| S03 | 0.99 | 10% | 51% | 18% | 2.3 | 2.3 |
| S04 | 0.53 | 16% | 29% | 24% | 1.6 | 1.5 |
| S05 | 0.95 | 10% | 51% | 10% | 2.7 | 2.8 |
| S06 | 0.82 | 12% | 46% | 15% | 1.5 | 1.6 |
| S07 | 0.76 | 13% | 52% | 15% | 1.1 | 1.2 |
| S08 | 0.95 | 10% | 54% | 13% | 1.7 | 2.4 |
| S09 | 0.78 | 12% | 88% | 12% | 1.3 | 2.3 |


| Movement | Rhythm | C3 power change, raw | after 50 Hz notch + 4-40 Hz band-pass + average reference | Subjects with a drop after the filter |
|---|---|---|---|---|
| flexion | mu 8-12 Hz | -25 % | -35 % | 8 of 9 |
| extension | mu 8-12 Hz | -10 % | -3 % | 6 of 9 |
| flexion | beta 16-24 Hz | -22 % | -28 % | 9 of 9 |
| extension | beta 16-24 Hz | -11 % | -32 % | 9 of 9 |


Figures: [before_after_whole_run.png](before_after_whole_run.png), [heartbeat_in_biceps.png](heartbeat_in_biceps.png), [c3_transition_into_movement.png](c3_transition_into_movement.png), [c3_power_change_9_subjects.png](c3_power_change_9_subjects.png); settings: [config_used.yaml](config_used.yaml).
