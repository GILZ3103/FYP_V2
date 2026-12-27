# M4 plan: EEG features (FBCSP and ERD)

Approved by the Sponsor on 2026-12-26. Built 2026-12-27; results: [04_eeg_features](../source_code/evaluation/results/04_eeg_features/). No M4 code existed when this was written. The method is in [MASTERPLAN.md](../MASTERPLAN.md) 7.3, 7.4 and 8; this file holds the requirements, the design choices and the checks already made.

## Rules
- **M4 closed 2026-12-28.** EEG-Q01 answer, accepted by the Sponsor: "The settings follow the published FBCSP method, and we tested each one. They are reasonable, but not proven to be the best." Tests: [parameters](../source_code/evaluation/results/04_eeg_features/parameters/summary.md). Do not call the settings "proven".
- **FBCSP stays as the EEG method (Sponsor, 2026-12-27).** Slow EEG (0.3-3 Hz) and band power were tried once on Biomed_SPC outside the project code; flexion vs extension 61 % for slow EEG in 0-1.5 s (chance 50 %), but the motion sensor alone gave 79 %, so head movement may explain part of it. The method is not changed.
- Do not edit `Documentation/References/`; the EEG-Q01 chat writes there.
- Filter bank order 2 (Sponsor, 2026-12-28). It was built with order 4 and compared on the same data: accuracy, selected features, delay ([A50](ASSUMPTIONS.md#a50), [before and after](../source_code/evaluation/results/04_eeg_features/parameters/9_filter_order_before_after.png)).
- 500 ms limits the system delay only: filters, vote, computing, wireless, screen. The full reaction time, window filling included, is always reported beside it.

## Requirements

| ID | Requirement | Pass mark |
|---|---|---|
| REQ-M4-01 | Training features = live features, with the recording replayed in pieces | difference ≤ 1e-9 |
| REQ-M4-02 | Changing future samples changes nothing earlier | exact |
| REQ-M4-03 | Delay of all EEG filters together, per band | ≤ 300 ms at order 4 (200 ms at order 2) |
| REQ-M4-04 | Finite values with 16 average-referenced channels, also with one flat, copied or noisy electrode | all finite |
| REQ-M4-05 | Eigenvalues sorted, filters normalised | exact order; unit tests |
| REQ-M4-06 | Test signal with a known, strong pattern: proves the code, not the method | > 90 % for three classes (chance 33 %) and > 90 % for flexion vs extension (chance 50 %) |
| REQ-M4-07 | Features kept per class model | exactly 8, the same on a rerun |
| REQ-M4-08 | ERD of a known 50 % power drop; a power rise | 0.50 ± 0.02; negative |
| REQ-M4-09 | Blink leftover on the new past-samples path | ≤ 0.10 per site |

Caution, not pass/fail: how many of the 8 features stay the same across 5 trial-wise splits. Try-out on 4 simulated people: about 2.8 of 8 (chance 1.8, caution below 4).

## Design

| Part | File | Choice |
|---|---|---|
| Pre-filter | `source_code/eeg/prefilter/eeg_prefilter.py` | `prefilter_eeg_windows` gets a filter mode, past samples only by default. The M2 checks in `source_code/evaluation/prefilter_checks.py` ask for zero-phase by name (OFFLINE ONLY). `filter_eeg_chunk` already carries its state, but returns only the referenced signal; the flat rule needs the signal before the average reference |
| Filter bank | `source_code/eeg/fbcsp/filter_bank.py` | On the running signal, before windowing; state carried; the 4–40 Hz pre-filter stays in the path (blink protection); first 1.5 s discarded |
| CSP | `source_code/eeg/fbcsp/csp_spatial_filters.py` | Whitening inside the real rank (cut-off 1e-10, code constant), then `eigh`; 2 filters per end; at least 10 trials per class |
| Features | `source_code/eeg/fbcsp/log_variance_features.py` | 36 per class model |
| Selection | `source_code/eeg/fbcsp/mutual_info_selection.py` | Ranked on one average per trial, fixed seed |
| ERD | `source_code/eeg/erd/erd_band_power.py` | 8–30 Hz at C3. Also listed under M9a: build it once |

- CSP and selection are refitted inside each split, on training trials only.
- Bad electrode: training stops and names it; live gives "no EEG decision".

## Checks already made (throwaway scripts, simulated EEG)

| Check | Result |
|---|---|
| Delay of all EEG filters, 4–8 Hz, at the band centre | 274 ms at order 4, 185 ms at order 2 (averaged over the filter's response: 317 and 187 ms, M4 build) |
| System delay at order 4 (vote 125 ms; 60 ms assumed for computing, wireless, screen) | about 459 ms; one wrong decision adds 125 ms and breaks the limit |
| Full reaction time at order 4 | about 709 ms |
| Settling, 4–8 Hz | 1.11 s at order 4, 0.72 s at order 2 |
| Plain `eigh` on 27 band and class cases | 17 errors, 4 nonsense results |
| With the rank step | all finite; rank 15, or 14 with a copied electrode |
| Computing per 125 ms step | 2.7 ms median, 29 ms at most |
