# M2 pre-filter: Biomed_SPC S01 run 01

Development check, public data: proves the code, not the method. Made by [prefilter_checks.py](../../../prefilter_checks.py).

| Channel | Unit | Raw mean | Raw SD | Filtered mean | Filtered SD |
|---|---|---|---|---|---|
| C3 | µV | 17,293.5 | 32.2 | -0.00 | 1.7 |
| biceps | file units | 15.9 | 378.1 | 0.00 | 196.6 |

- EEG windows dropped by the artefact flags: 0 of 964.
- Heartbeat-like spikes: 227, median interval 0.51 s.
- After the M2 filter they are 19% of the time but 70% of the energy.
- With half grid minus half grid (proposal, not in the pipeline): 19% of the energy.

Figures: [before_after_whole_run.png](before_after_whole_run.png), [heartbeat_in_biceps.png](heartbeat_in_biceps.png); settings: [config_used.yaml](config_used.yaml).
