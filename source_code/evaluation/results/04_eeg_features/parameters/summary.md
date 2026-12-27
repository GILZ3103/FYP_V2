# What each FBCSP setting does (one changed at a time)

9 real people (Biomed_SPC, one arm, real movement). Made by [fbcsp_parameter_sweep.py](../../../fbcsp_parameter_sweep.py). Trained on 3 runs (42 movement trials, about one calibration block), tested on the other 5, 4 rotations. Accuracy per window, 50 % = guessing.

Change = difference from the current setting in points, with its 95 % interval over the 9 people. BETTER / WORSE only when the interval excludes 0; not corrected for the number of settings compared, so one or two false alarms are expected. The comparison started from filter order 4; order 2 was adopted afterwards. "Before movement" is the 2 s fixation, not true rest. Delay = slowest band, energy-weighted, limit 500 ms; reaction = delay + half a window.

## Number of bands over 4-40 Hz (band width)

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 (36 Hz) | 67.0 % | +0.3 ± 2.8 no clear change | 52.0 % | +1.0 ± 1.2 no clear change | 74.5 % | 100 % | 239 | 489 |
| 3 (12 Hz) | 68.9 % | +2.2 ± 1.6 BETTER | 52.1 % | +1.1 ± 1.7 no clear change | 81.1 % | 79 % | 306 | 556 |
| 6 (6 Hz) | 68.0 % | +1.3 ± 1.0 BETTER | 51.4 % | +0.5 ± 1.8 no clear change | 82.7 % | 55 % | 406 | 656 |
| 7 (5.14 Hz) | 67.6 % | +0.9 ± 1.2 no clear change | 51.7 % | +0.7 ± 1.4 no clear change | 82.6 % | 56 % | 439 | 689 |
| 9 (4 Hz) **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |
| 12 (3 Hz) | 66.1 % | -0.6 ± 1.1 no clear change | 50.8 % | -0.2 ± 1.2 no clear change | 83.8 % | 39 % | 595 OVER | 845 |
| 18 (2 Hz) | 63.6 % | -3.1 ± 1.0 WORSE | 50.4 % | -0.6 ± 1.9 no clear change | 84.3 % | 30 % | 776 OVER | 1026 |

## Frequency range, bands kept 4 Hz wide

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 8-32 Hz (6 bands) | 67.3 % | +0.6 ± 0.5 BETTER | 50.9 % | -0.1 ± 0.8 no clear change | 82.7 % | 52 % | 460 | 710 |
| 4-28 Hz (6 bands) | 67.3 % | +0.6 ± 0.5 BETTER | 50.9 % | -0.0 ± 0.9 no clear change | 82.7 % | 54 % | 502 OVER | 752 |
| 4-32 Hz (7 bands) | 67.1 % | +0.4 ± 0.3 BETTER | 51.2 % | +0.2 ± 1.0 no clear change | 82.9 % | 50 % | 502 OVER | 752 |
| 8-40 Hz (8 bands) | 66.8 % | +0.1 ± 0.3 no clear change | 50.5 % | -0.4 ± 0.5 no clear change | 82.9 % | 49 % | 460 | 710 |
| 4-40 Hz (9 bands) **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |

## CSP filters per end

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 66.2 % | -0.5 ± 1.0 no clear change | 50.7 % | -0.3 ± 1.4 no clear change | 83.4 % | 63 % | 502 OVER | 752 |
| 2 **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |
| 3 | 67.3 % | +0.6 ± 0.6 no clear change | 50.5 % | -0.5 ± 1.1 no clear change | 82.4 % | 43 % | 502 OVER | 752 |
| 4 | 67.0 % | +0.3 ± 0.6 no clear change | 50.3 % | -0.7 ± 0.7 WORSE | 81.9 % | 41 % | 502 OVER | 752 |

## Number of selected features

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 2 | 63.7 % | -3.0 ± 1.8 WORSE | 49.8 % | -1.1 ± 1.3 no clear change | 74.3 % | 27 % | 502 OVER | 752 |
| 4 | 65.5 % | -1.2 ± 1.1 WORSE | 50.4 % | -0.5 ± 0.9 no clear change | 78.6 % | 37 % | 502 OVER | 752 |
| 8 **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |
| 12 | 66.8 % | +0.1 ± 0.5 no clear change | 50.4 % | -0.5 ± 0.4 WORSE | 86.0 % | 54 % | 502 OVER | 752 |
| 16 | 66.7 % | +0.0 ± 0.9 no clear change | 50.6 % | -0.3 ± 0.5 no clear change | 87.6 % | 62 % | 502 OVER | 752 |
| 36 | 66.2 % | -0.5 ± 1.2 no clear change | 51.2 % | +0.2 ± 0.9 no clear change | 91.7 % | 100 % | 502 OVER | 752 |

## Filter order (steepness of the band edges)

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 2 | 68.5 % | +1.8 ± 1.1 BETTER | 50.9 % | -0.1 ± 1.1 no clear change | 82.6 % | 47 % | 372 | 622 |
| 4 **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |
| 6 | 65.6 % | -1.1 ± 1.1 no clear change | 50.5 % | -0.4 ± 1.0 no clear change | 83.0 % | 47 % | 624 OVER | 874 |

## Window length (s)

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 63.8 % | -2.9 ± 0.8 WORSE | 51.0 % | -0.0 ± 0.7 no clear change | 77.4 % | 45 % | 502 OVER | 627 |
| 0.5 **(start)** | 66.7 % | - | 51.0 % | - | 83.1 % | 47 % | 502 OVER | 752 |
| 1.0 | 71.7 % | +5.0 ± 1.3 BETTER | 50.8 % | -0.1 ± 0.9 no clear change | 89.5 % | 51 % | 502 OVER | 1002 |
| 1.5 | 74.3 % | +7.6 ± 1.9 BETTER | 49.8 % | -1.2 ± 1.4 no clear change | 92.3 % | 52 % | 502 OVER | 1252 |

## Follow-up: number of bands with order 2

| Value | Moving: accuracy | Moving: change | Flex/ext: accuracy | Flex/ext: change | Moving: on training trials | Same features chosen again | Delay (ms) | Reaction (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 (36 Hz) | 66.9 % | -1.6 ± 3.6 no clear change | 52.0 % | +1.1 ± 0.8 BETTER | 74.5 % | 100 % | 226 | 476 |
| 3 (12 Hz) | 69.2 % | +0.7 ± 1.6 no clear change | 51.8 % | +1.0 ± 1.1 no clear change | 80.6 % | 78 % | 262 | 512 |
| 6 (6 Hz) | 69.2 % | +0.7 ± 1.1 no clear change | 52.0 % | +1.1 ± 1.4 no clear change | 82.2 % | 58 % | 319 | 569 |
| 7 (5.14 Hz) | 69.1 % | +0.6 ± 1.1 no clear change | 51.9 % | +1.0 ± 1.1 no clear change | 82.4 % | 55 % | 337 | 587 |
| 9 (4 Hz) **(compared with)** | 68.5 % | - | 50.9 % | - | 82.6 % | 47 % | 372 | 622 |

