# M1 (Data) milestone report

Date: 2026-12-21. Milestone row: [MASTERPLAN section 13](../../../../MASTERPLAN.md#13-milestones), M1. Everything here is a
**development check**: it proves the code, not the method.

## 1. Verdict per requirement (Refine, G5)

| ID | Requirement | Measured | Verdict | Decision |
|---|---|---|---|---|
| REQ-M1-01 | SessionRecording round trip | save → load identical (539 338 EEG + 1 078 675 EMG samples, 320 markers, F) | met | Accept |
| REQ-M1-02 | Simulator stores the known F(t) | stored F = `simulate_fatigue_curve` exactly; F rises in 8/8 sets; set-end F 0.22 → 0.77; falls in all 3 recovery rests (0.77→0.55, 0.60→0.31, 0.39→0.07) | met | Accept |
| REQ-M1-03 | Simulated EMG carries fatigue | ρ(MDF, F) = −0.900, ρ(RMS, F) = 1.000 over 80 repetitions; MDF 85.2 → 64.8 Hz; 1000 Hz | met | Accept |
| REQ-M1-04 | Simulated EEG carries ERD and class info | 16 sites in config order at 500 Hz; C3 mu −68 %, beta −66 % (target ≤ −30 %); flexion vs extension pattern r = 0.43 (target < 0.9) | met | Accept |
| REQ-M1-05 | Simulator labels | 40 calibration cues; 8 fatigue sets; Borg 2, 4, 5, 6, 6, 7, 7, 8 = rule from F; stops at 8 | met | Accept |
| REQ-M1-06 | Kueper loader | AA56D multi_set1: 16 sites by name, biceps + triceps at 1000 Hz, 15 flexion + 15 extension + 6 error markers; file vs loaded max difference 0 µV | met | Accept (start-anchoring limitation, [A30](../../../../Documentation/ASSUMPTIONS.md#a30)) |
| REQ-M1-07 | Biomed_SPC loader | S01 run 01: 16 of 16 sites at 250 Hz, biceps grid mean at 2000 Hz, no triceps; rest 1 (29.8 s lead-in), fixation 14, flexion 7, extension 7, pause_noise 14; max difference 0 | met | Accept (rest source changed by the Sponsor at step a: lead-in only, [A32](../../../../Documentation/ASSUMPTIONS.md#a32); units [A31](../../../../Documentation/ASSUMPTIONS.md#a31)) |
| REQ-M1-08 | File replay | channel and EMG-rate checks fire (tests); markers within 1 sample: max offset **0 samples** (simulator 40 markers at 500 / 1000 Hz; Biomed_SPC 26 markers at 250 / 2000 Hz) | met | Accept |
| REQ-M1-09 | Round trip simulator → file → replay → SessionRecording | samples identical (EEG and EMG, both replays); labels identical; offsets 0 | met | Accept |

**G5: all 9 requirements accepted.** No criterion was lowered.

## 2. Validation (step c, G3)

- **pytest:** 255 passed in 36.9 s, real-data smoke tests included (none skipped).
- **Section 14 check, 7.2 Acquisition:** replayed markers land on the same sample (max offset 0, limit ±1); the EEG channel check
  and the EMG rate check fire (tests below).
- **Findings:** one new **minor** finding, fixed: Biomed_SPC EEG was multiplied by the EMG unit factor (A31). The factor is 1, so
  no value changed; the EEG is µV per the data dictionary and is now unscaled; the constant is renamed `EMG_UV_PER_FILE_UNIT`.
  Earlier Validate part A findings F1, F2, F4, F12 were fixed in step b; the other nine minor findings (F3, F5–F11, F13) were not
  taken into Refine. No blocking or major finding.

| Requirement | Tests (all pass) |
|---|---|
| REQ-M1-01 | [test_session_recording.py](../../../../tests/datasets/test_session_recording.py): round trip exact, without F / native rates / missing sites, 14 rejection cases, load errors, marker vocabulary, Borg labels |
| REQ-M1-02 | [test_fatigue_curve.py](../../../../tests/datasets/simulator/test_fatigue_curve.py): hand values, range, time constants; [test_simulate_session.py](../../../../tests/datasets/simulator/test_simulate_session.py): stored F = curve, rises in every set, set-end F climbs, falls in recovery, zero before the block |
| REQ-M1-03 | [test_emg_simulator.py](../../../../tests/datasets/simulator/test_emg_simulator.py): MDF falls / RMS rises with F, active muscle follows the movement, band-limited noise |
| REQ-M1-04 | [test_eeg_simulator.py](../../../../tests/datasets/simulator/test_eeg_simulator.py): C3 drop ≥ 30 %, patterns differ, ERD deepens with F, weights by site name; test_simulate_session: layout matches config |
| REQ-M1-05 | test_simulate_session: calibration cues, repetitions per set, Borg follows F and stops the block, default Borg list, max-set guard; test_fatigue_curve: Borg rule (9 cases) |
| REQ-M1-06 | [test_kueper_loader.py](../../../../tests/datasets/test_kueper_loader.py): 7 synthetic BrainVision + eego tests and the AA56D smoke test |
| REQ-M1-07 | [test_biomed_spc_loader.py](../../../../tests/datasets/test_biomed_spc_loader.py): 6 synthetic csv tests and the S01 run 01 smoke test |
| REQ-M1-08 | [test_file_replay.py](../../../../tests/acquisition/test_file_replay.py): wrong channel list stops the receiver, 500 Hz EMG stops it, unequal EEG / EMG length |
| REQ-M1-09 | test_file_replay: simulator → file → LSL → SessionRecording round trip |

## 3. Evaluation (step d, G4)

Every criterion has a measured number and a verdict. Figures, numbers and the config used:

| Source | Summary | Figures |
|---|---|---|
| Simulator (default seed) | [simulator/summary.md](simulator/summary.md) | S1–S7, H1–H3, 3D-a/b/c |
| Kueper AA56D multi_set1 | [kueper/summary.md](kueper/summary.md) | D1–D4, H1–H3 |
| Biomed_SPC S01 run 01 | [biomed_spc/summary.md](biomed_spc/summary.md) | D1–D4, H1–H3, S7 (replay at 250 / 2000 Hz) |

Regenerate with [make_m1_figures.py](make_m1_figures.py) (about 5 minutes; the replays run at real speed).

## 4. Observations for later milestones (not M1 defects)

- **Biomed_SPC biceps:** sharp spikes about every 0.6 s in the raw grid mean (D2), most likely ECG pickup → M2 EMG pre-filter.
- **Biomed_SPC EEG:** large DC offset (C3 about 17 300 µV raw) → removed by the M2 band-pass.
- **Raw-data ERD:** C3 8–30 Hz change after flexion cues is +5 % (Kueper) and −11 % (Biomed_SPC) on raw, unfiltered data; no
  ERD claim is made before M2 filtering and M4 features.
- **Kueper:** 6 error markers (S96) in this run; M5 decides whether error trials are excluded.

## 5. Sponsor decisions in M1 (this session)

- S04 run 01 lead-in (118.6 s, genuine): loader unchanged; M5 caps rest per run near the longest normal lead-in (about 47 s,
  exact value from all 16 runs) → [A32](../../../../Documentation/ASSUMPTIONS.md#a32).
- `LSL_WAIT_TIMEOUT_S` and `LSL_FLUSH_LINGER_S` stay in code (operational, not signal settings) →
  [file_replay.py](../../../acquisition/file_replay.py).

## 6. Close-out

- Assumptions: every ID cited in code (A01–A33) exists; A30 got its missing status cell; A31 and A32 updated.
- Log: 20 mis-dated rows (2026-12-22) corrected to 2026-12-21 (time unknown); this session's rows appended.
- Open items unchanged: [SPONSOR_TODO.md](../../../../Documentation/SPONSOR_TODO.md) 1, 2a (rest of A23), 2b, 3 (M9).
- Known broken links are only links to files planned for M2–M10 in ASSUMPTIONS.md (A1–A24 rows) and examples in AGENT_ROLES.md.
