# M4 result figures

Made by [eeg_feature_figures.py](../../../eeg_feature_figures.py): `.venv/Scripts/python.exe -m source_code.evaluation.eeg_feature_figures`. Development check, settings provisional. Filter order 2 unless stated. The thesis may use real recordings only: leave out the simulated people.

| Figure | Question | Data |
|---|---|---|
| [1_accuracy_per_person.png](1_accuracy_per_person.png) | Can FBCSP tell the movements apart in one 0.5 s window? | 9 real people (Biomed_SPC), 5 simulated |
| [2_selected_bands.png](2_selected_bands.png) | Which rhythms are chosen, and are they the same in every person? | 9 real people |
| [3_delay_vs_limit.png](3_delay_vs_limit.png) | Is the system delay under 500 ms with filter order 4 or 2? | calculated from the filters |
| [4_csp_maps_two_halves.png](4_csp_maps_two_halves.png) | Does CSP learn the same scalp map from two halves of the trials? | 1 real person (S01, fixed in advance) |
| [5_csp_difference_on_new_trials.png](5_csp_difference_on_new_trials.png) | Does the learned difference hold on new trials? | 9 real people |
| [6_erd_and_blink.png](6_erd_and_blink.png) | Does C3 power drop in movement, and are blinks removed? | ERD: 5 simulated; blinks: 9 real people |
| [7_brain_activity_grid.png](7_brain_activity_grid.png) | Where is the brain active in flexion and in extension? | 9 real people |
