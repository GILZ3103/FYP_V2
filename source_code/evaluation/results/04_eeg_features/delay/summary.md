# EEG delay (REQ-M4-03)

Calculated from the filter designs; computing time measured here. Development check: proves the code, not the method. Made by [eeg_feature_checks.py](../../../eeg_feature_checks.py); settings: [config_used.yaml](config_used.yaml).

9 bands, 2 CSP filters per end and 8 features are provisional.

## Delay of notch + 4-40 Hz band-pass + band filter (ms)

Pass mark (REQ-M4-03), at the band centre: 300 ms at order 4, 200 ms at order 2. The band-pass and notch keep their own order in both cases; only the filter bank order changes.

| Bank order | Band (Hz) | Centre | Mean in band | Worst in band | Energy-weighted | Pass mark |
|---|---|---|---|---|---|---|
| 4 | 4-8 | 274 | 341 | 625 at 4.0 Hz | 317 | met |
| 4 | 8-12 | 235 | 282 | 421 at 8.2 Hz | 275 | met |
| 4 | 12-16 | 227 | 272 | 380 at 12.2 Hz | 265 | met |
| 4 | 16-20 | 225 | 268 | 364 at 16.2 Hz | 261 | met |
| 4 | 20-24 | 224 | 267 | 355 at 20.2 Hz | 260 | met |
| 4 | 24-28 | 225 | 268 | 350 at 24.2 Hz | 261 | met |
| 4 | 28-32 | 226 | 269 | 348 at 28.2 Hz | 262 | met |
| 4 | 32-36 | 228 | 271 | 347 at 32.2 Hz | 264 | met |
| 4 | 36-40 | 228 | 271 | 346 at 36.2 Hz | 265 | met |
| 2 | 4-8 | 185 | 215 | 351 at 4.2 Hz | 187 | met |
| 2 | 8-12 | 142 | 156 | 196 at 8.4 Hz | 144 | met |
| 2 | 12-16 | 133 | 146 | 173 at 12.5 Hz | 134 | met |
| 2 | 16-20 | 130 | 143 | 165 at 16.6 Hz | 131 | met |
| 2 | 20-24 | 129 | 142 | 161 at 20.6 Hz | 130 | met |
| 2 | 24-28 | 129 | 142 | 160 at 24.6 Hz | 130 | met |
| 2 | 28-32 | 131 | 143 | 160 at 28.6 Hz | 132 | met |
| 2 | 32-36 | 133 | 145 | 161 at 32.6 Hz | 134 | met |
| 2 | 36-40 | 133 | 145 | 161 at 36.6 Hz | 134 | met |

## System delay and reaction time (ms), written as: from centre delay / from energy-weighted delay

System delay = filters + vote 125 + 60 assumed for computing, wireless and screen; limit 500 ms. One wrong decision adds 125. Full reaction time = system delay + 250 window filling.

| Bank order | Band (Hz) | System delay | With one wrong decision | Full reaction time (no wrong decision) |
|---|---|---|---|---|
| 4 | 4-8 | 459 / 502 | 584 / 627 | 709 / 752 |
| 4 | 8-12 | 420 / 460 | 545 / 585 | 670 / 710 |
| 4 | 12-16 | 412 / 450 | 537 / 575 | 662 / 700 |
| 4 | 16-20 | 410 / 446 | 535 / 571 | 660 / 696 |
| 4 | 20-24 | 409 / 445 | 534 / 570 | 659 / 695 |
| 4 | 24-28 | 410 / 446 | 535 / 571 | 660 / 696 |
| 4 | 28-32 | 411 / 447 | 536 / 572 | 661 / 697 |
| 4 | 32-36 | 413 / 449 | 538 / 574 | 663 / 699 |
| 4 | 36-40 | 413 / 450 | 538 / 575 | 663 / 700 |
| 2 | 4-8 | 370 / 372 | 495 / 497 | 620 / 622 |
| 2 | 8-12 | 327 / 329 | 452 / 454 | 577 / 579 |
| 2 | 12-16 | 318 / 319 | 443 / 444 | 568 / 569 |
| 2 | 16-20 | 315 / 316 | 440 / 441 | 565 / 566 |
| 2 | 20-24 | 314 / 315 | 439 / 440 | 564 / 565 |
| 2 | 24-28 | 314 / 315 | 439 / 440 | 564 / 565 |
| 2 | 28-32 | 316 / 317 | 441 / 442 | 566 / 567 |
| 2 | 32-36 | 318 / 319 | 443 / 444 | 568 / 569 |
| 2 | 36-40 | 318 / 319 | 443 / 444 | 568 / 569 |

## Computing time per 125 ms step on this laptop (400 steps: pre-filter, bank, artefact flags, features of 3 class models; no classifier)

| Bank order | Median (ms) | Max (ms) |
|---|---|---|
| 4 | 37.3 | 197.7 |
| 2 | 29.0 | 59.9 |

