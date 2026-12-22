# M1 (Data) milestone report

Date: 2026-12-21. Milestone row: [MASTERPLAN section 13](../../../../MASTERPLAN.md#13-milestones), M1. Everything here is a
**development check**: it proves the code, not the method.

## 1. Verdict per requirement (Refine, G5)

| ID | Requirement | Measured | Verdict | Decision |
|---|---|---|---|---|
| REQ-M1-01 | SessionRecording round trip | save → load identical (539 338 EEG + 1 078 675 EMG samples, 320 markers, F) | met | Accept |
| REQ-M1-02 | Simulator stores the known F(t) | stored F = `simulate_fatigue_curve` exactly; F rises in 8/8 sets; set-end F 0.22 → 0.77; falls in all 3 recovery rests (0.77→0.55, 0.60→0.31, 0.39→0.07) | met | Accept |
| REQ-M1-03 | Simulated EMG carries fatigue | **Revised, see section 7.** Against the same session without fatigue, last set (F = 0.73): MDF × 0.75 (set: 0.71), RMS × 1.35 (set: 1.37); 1000 Hz | met | Accept (Sponsor, 2026-12-22) |
| REQ-M1-04 | Simulated EEG carries ERD | **Revised, see section 7.** 16 sites in config order at 500 Hz; neighbouring sites r = 0.93; drops within the gap between two real groups in 8 of 8 comparisons | met | Accept (Sponsor, 2026-12-22) |
| REQ-M1-05 | Simulator labels | 40 calibration cues; 8 fatigue sets; Borg 2, 4, 5, 6, 6, 7, 7, 8 = rule from F; stops at 8 | met | Accept |
| REQ-M1-06 | Kueper loader | AA56D multi_set1: 16 sites by name, biceps + triceps at 1000 Hz, 15 flexion + 15 extension + 6 error markers; file vs loaded max difference 0 µV | met | Accept (start-anchoring limitation, [A30](../../../../Documentation/ASSUMPTIONS.md#a30)) |
| REQ-M1-07 | Biomed_SPC loader | S01 run 01: 16 of 16 sites at 250 Hz, biceps grid mean at 2000 Hz, no triceps; rest 1 (29.8 s lead-in), fixation 14, flexion 7, extension 7, pause_noise 14; max difference 0 | met | Accept (rest source changed by the Sponsor at step a: lead-in only, [A32](../../../../Documentation/ASSUMPTIONS.md#a32); units [A31](../../../../Documentation/ASSUMPTIONS.md#a31)) |
| REQ-M1-08 | File replay | channel and EMG-rate checks fire (tests); markers within 1 sample: max offset **0 samples** (simulator 40 markers at 500 / 1000 Hz; Biomed_SPC 26 markers at 250 / 2000 Hz) | met | Accept |
| REQ-M1-09 | Round trip simulator → file → replay → SessionRecording | samples identical (EEG and EMG, both replays); labels identical; offsets 0 | met | Accept |

**G5 (2026-12-21): all 9 requirements accepted.** Reopened 2026-12-22: REQ-M1-03 and -04 have new criteria, accepted by the Sponsor the same day (section 7).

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
| REQ-M1-03 | [test_emg_simulator.py](../../../../tests/datasets/simulator/test_emg_simulator.py): fatigue lowers every frequency and raises the level by the known factor; pulses, size and both muscles realistic |
| REQ-M1-04 | [test_eeg_simulator.py](../../../../tests/datasets/simulator/test_eeg_simulator.py): typical drop and differences between people, ERD deepens with F, shared signal, sites by name; [test_simulator_model.py](../../../../tests/datasets/simulator/test_simulator_model.py): fitted file, new people, timing of the curves |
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

## 7. Reopened 2026-12-22: simulator signals fitted to real people

**Why.** The Sponsor found that the simulated signals did not behave like real EEG and EMG. The first evaluation had compared the
simulator only with its own settings. Sections 2 to 6 above describe the state of 2026-12-21.

**What changed.** The EEG and EMG are now generated from statistics of Biomed_SPC and Kueper
([A27](../../../../Documentation/ASSUMPTIONS.md#a27), [A28](../../../../Documentation/ASSUMPTIONS.md#a28)). Protocol, fatigue curve,
Borg rule, markers and the `simulate_session` interface are unchanged. Each seed is now a different simulated person.

**Check: fitted on one half of the real people, compared with the other half, then swapped** (32 simulated people per test, no
fatigue; medians of both tests; [summary](simulator_check/project_simulator/summary.txt)):

| | Real | Old simulator | New simulator |
|---|---|---|---|
| Mu drop, flexion / extension (16 sites) | −40 / −15 % | −25 / −25 % | −31 / −15 % |
| Beta drop, flexion / extension | −31 / −26 % | −24 / −24 % | −30 / −23 % |
| Beta rebound after extension | +14 % | 0 % | +16 % |
| Neighbouring sites, correlation | 0.93 | 0.00 | 0.93 |
| Movement vs rest (EEG accuracy) | 80 % | 91 % | 82 % |
| Flexion vs extension (EEG accuracy) | 58 % | 100 % | 53 % |
| Biceps level in flexion | 14 µV | 50 µV | 13 µV |
| Biceps median frequency | 46 Hz | 90 Hz | 48 Hz |
| Biceps pulse width | 0.45 s | 2.73 s | 0.45 s |
| Biceps in extension, % of flexion | 82 % (Kueper) | 4 % | 52 % (follows Biomed_SPC) |

Figures: [all scores](simulator_check/project_simulator/N4_scores.png), [muscles](simulator_check/project_simulator/N3_muscles.png),
[mu, all sites](simulator_check/project_simulator/N2_all_electrodes_mu_flexion.png). The old numbers and the trial are in
[simulator_check/](simulator_check/summary_new_simulator.txt).

**New criteria (accepted by the Sponsor, 2026-12-22).**

| ID | Old | New | Why |
|---|---|---|---|
| REQ-M1-03 | ρ(MDF, F) < −0.8 and ρ(RMS, F) > 0.8 per repetition | Fatigue changes MDF and RMS by the factors in simulator.yaml (± 0.1), measured against the same session without fatigue | Real muscle levels vary 28–49 % between trials, about as much as the assumed RMS rise (up to 37 %) |
| REQ-M1-04 | C3 ≥ 30 % below rest; site patterns differ (r < 0.9) | Neighbouring sites r > 0.8; drops no further from real people than two real groups are from each other | Real people range from −78 to +30 % at C3, and their flexion and extension patterns barely differ |

**Consequences for later milestones.**
- **M4:** "CSP separates simulated classes > 90 %" cannot hold for flexion vs extension.
- **M6:** "Spearman(f, true F) > 0.8" is at risk. Over 12 simulated sessions, per set, MDF follows F (median ρ about −0.9) but RMS
  hardly does (about 0.2).
- **M5 and later:** never test on a person the simulator was fitted to; refit with `fit_simulator_model.py --exclude`.
- **Repeated sessions:** a seed fixes the person and the session together; "3 sessions of the same person" is not possible yet.

**Limits.** 9 people for EEG, 8 for EMG. The triceps is provisional (orthosis; [to-do item 6](../../../../Documentation/SPONSOR_TODO.md)). The fatigue sizes are still assumptions. No public
data has 1 s repetitions.
