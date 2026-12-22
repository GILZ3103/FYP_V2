# M2 (Pre-processing) milestone report

Date: 2026-12-22. Milestone row: [MASTERPLAN section 13](../../../../MASTERPLAN.md#13-milestones), M2. Everything here is a
**development check** on public and simulated data: it proves the code, not the method.

## 1. Verdict per requirement (accepted by the Sponsor 2026-12-22, G5)

| ID | Requirement | Measured | Verdict |
|---|---|---|---|
| REQ-M2-01 | 50 Hz removed by at least 30 dB | EEG and EMG, offline and live: nothing measurable left (below −100 dB) | met |
| REQ-M2-02 | Useful frequencies kept within 1 dB | C3 8–12 Hz and biceps 90–110 Hz: change below 0.01 dB | met |
| REQ-M2-03 | Live chain in chunks equals one pass | Equal (unit tests); live is later than offline by 22 ms (EEG) and 1 ms (EMG) | met |
| REQ-M2-04 | Window count, overlap, EEG and EMG aligned | Counts equal the formula for all 4 window types; largest end difference 1.0 ms | met |
| REQ-M2-05 | EEG chain equals its parts | Equal (unit test) | met |
| REQ-M2-06 | Re-referenced EEG averages to 0 | Largest channel mean about 10⁻¹⁵ µV | met |
| REQ-M2-07 | Artefact flags fire on bad windows only | Synthetic artefacts flagged (unit tests); simulator 0 of 8,626 windows flagged | met |
| REQ-M2-08 | EMG below 1000 Hz refused | Error raised (unit tests) | met |
| REQ-M2-09 | Simulator run with before / after figures | [simulator/summary.md](simulator/summary.md) | met |
| REQ-M2-10 | Leftover blink ≤ 0.10 of the blink at the eye, every site | Highest site median 0.018 (FC3); highest single subject 0.039 (FC4, S07) | met |

## 2. Limits to carry forward

1. **Blinks (A40).** The check passes, but three sites near the front (FC3, FC1, FC2) keep an average blink of 2.7–4.1 µV, which is
   larger than the usual filtered EEG there (1 SD). The artefact flags drop only 30 of 11,391 windows that hold a blink. Blinks are most
   frequent 0.5–0.75 s after the cue, at a similar rate for flexion and extension, and differ between rest and movement. So
   movement vs rest could look better than it is. **M5 must repeat it without the windows that hold a blink.**
   C3, used for fatigue ERD, keeps only 0.8 µV.
2. **Heartbeat in the Biomed_SPC biceps (A41).** Not removed; the Sponsor keeps the mean of 32 electrodes for now
   ([to-do item 5](../../../../Documentation/SPONSOR_TODO.md)). Best decided before M3.
3. **Mains drift (A38).** At 49.9 Hz the live EMG chain removes only 18.5 dB. Check this in own recordings.
4. **Simulator.** These numbers use the current simulator, whose EEG sites are independent of each other, unlike real EEG. If the
   simulator changes, re-run the simulator check.

## 3. Figures

| Data | Figures |
|---|---|
| Simulator | [whole session](simulator/before_after_whole_run.png), [spectrum](simulator/spectrum_before_after.png) |
| Blinks, Biomed_SPC | [average blink](blink_leak/blink_locked_average.png), [leftover per site](blink_leak/leftover_per_site.png), [blinks around the cue](blink_leak/blinks_around_cue.png) |
| Biomed_SPC S01 | [whole run](biomed_spc/before_after_whole_run.png), [heartbeat](biomed_spc/heartbeat_in_biceps.png), [C3 into movement](biomed_spc/c3_transition_into_movement.png), [C3 power, 9 subjects](biomed_spc/c3_power_change_9_subjects.png) |
| Kueper AA56D | [whole run](kueper/before_after_whole_run.png) |

Repeat everything with `.venv/Scripts/python.exe -m source_code.evaluation.prefilter_checks`
(add `simulator`, `blink` or `public` to run one part).
