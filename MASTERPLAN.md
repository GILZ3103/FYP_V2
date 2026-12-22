# MASTERPLAN: EEG–EMG Hybrid Digital Twin for Elbow Flexion–Extension Recognition and Fatigue Level Classification

**Status:** approved plan, ready to build (2026-12-20). **This file is the single source of truth for every build session.**
Related: [Documentation/ASSUMPTIONS.md](Documentation/ASSUMPTIONS.md) (assumption log) · [Documentation/AGENT_ROLES.md](Documentation/AGENT_ROLES.md) (locked agent prompts) · FYP plan doc: https://claude.ai/artifact/DjYZKzLEJHskgAheoXSzEL · Fatigue model doc: https://claude.ai/artifact/8CBd4C9tLySVzZomuqpGh3

## Contents
1. [Project summary](#1-project-summary)
2. [Deliverables](#2-deliverables)
3. [Build protocols](#3-build-protocols)
4. [Hardware and electrodes](#4-hardware-and-electrodes)
5. [Datasets](#5-datasets)
6. [System overview](#6-system-overview)
7. [Process flows](#7-process-flows)
8. [Variable dictionary](#8-variable-dictionary)
9. [Conditions, thresholds and decision rules](#9-conditions-thresholds-and-decision-rules)
10. [Sliding windows](#10-sliding-windows)
11. [Experiment protocol and constants](#11-experiment-protocol-and-constants)
12. [Folder layout](#12-folder-layout)
13. [Milestones](#13-milestones)
14. [Validation check per stage](#14-validation-check-per-stage)
15. [Assumptions](#15-assumptions)
16. [Limitations](#16-limitations)
17. [Open decisions](#17-open-decisions)
18. [Start prompt for a new chat](#18-start-prompt-for-a-new-chat)

---

## 1. Project summary
Healthy participants do repeated elbow flexion–extension while 16-channel EEG and biceps/triceps EMG are recorded. The system has two branches:
- **Activity branch:** EEG and EMG decoders each give probabilities for rest / flexion / extension.
- **Fatigue branch:** a k-NN fatigue score f (BenAbdallah et al. 2025, Eq. 3), extended with an EEG ERD feature, gives the fatigue level. It also sets the fusion weight α = 0.2 + 0.6 f (Eq. 4).

The two branches meet in a fatigue-weighted, three-class fusion (Eq. 2). The result drives a digital twin, an operator dashboard and a session database for the lifetime report.

## 2. Deliverables
Five deliverables are core and three are stretch goals; the core set alone makes a complete project.

| # | Deliverable | Scope | Output | Produced by (section 7) | Metric |
|---|---|---|---|---|---|
| 1 | Activity classification | Core | Rest / flexion / extension per window | 7.4, 7.5, 7.7 | Accuracy, per-class F1, confusion matrix, decision delay; EMG-only vs EEG-only vs fused |
| 2 | Dominant signal by fatigue state | Core | EEG vs EMG contribution at low, moderate, high fatigue | 7.10 (dominance by level) | Per-level accuracy of each decoder; paper α vs fixed α = 0.5 |
| 3 | Fatigue level | Core | Low / moderate / high per window | 7.6 | Accuracy, macro F1, Spearman correlation of f with Borg; EMG-only vs EMG + ERD |
| 4 | Lifetime report | Core (basic), stretch (RAG) | Session history, fatigue recovery, EEG-to-EMG latency trend | 7.9 | Every report number matches the database |
| 7 | Operator dashboard | Core | Live signals, action, fatigue level, alerts | 7.8 | SUS score; latency < 500 ms |
| 5 | Optimal training sequence | Stretch | Sets, repetitions and rest per person | 7.6 (prediction) | Predicted vs actual repetitions to high |
| 6 | Guide video (Remotion) | Stretch | Animated movement and pace | separate `remotion/` | Participants follow it unaided |
| 8 | User feedback report | Stretch | Plain-language summary and advice | 7.9 | Clarity rating |

## 3. Build protocols
These rules bind every build session.

### P1. Multi-agent workflow
The build team is organised around the parts of this system, like a small biomedical device company. The user is the **Project Sponsor** (final authority); the main session is the **Product Manager (PM)**. Each engineer owns one part of the system (its folders are fixed in the ownership map of [Documentation/AGENT_ROLES.md](Documentation/AGENT_ROLES.md)). Every milestone runs five phases, each with one owner and one exit gate: **Identify → Design → Validate → Evaluate → Refine**. Agents are spawned only when a phase needs them. Folders with different owners are built in parallel; dependent steps run in order. Every file or folder change gets a timestamped row in [Documentation/LOGS.md](Documentation/LOGS.md).

| Role | Agent | Owns |
|---|---|---|
| Product Manager | main session | Requirements, gates, MASTERPLAN.md, LOGS.md |
| Signal-Chain Systems Engineer | `Plan` | Design spec: interfaces, config keys, windows, clocking |
| Acquisition & Dataset Engineer | `general-purpose` | `config/`, `source_code/acquisition/`, `source_code/datasets/`, `source_code/common/` filters and windows |
| EEG Decoding Engineer | `general-purpose` | `source_code/eeg/` (pre-filter, FBCSP, ERD, classifier) |
| EMG Engineer | `general-purpose` | `source_code/emg/` (pre-filter, activity and fatigue features, classifier) |
| Fatigue & Fusion Engineer | `general-purpose` | `source_code/fatigue/`, `source_code/fusion/`, `source_code/common/feature_scaling.py` |
| Evaluation & Statistics Scientist | `general-purpose` | `source_code/evaluation/`, `source_code/coupling/`, each stage folder's `results/` subfolder; the Evaluate phase of every milestone |
| Digital Twin & Reporting Engineer | `general-purpose` | `source_code/twin/`, `source_code/report/`, `apps/` |
| Integration & Real-time Test Engineer | `general-purpose` | Offline, replay and live runs; latency |
| Signal QA / Verification Engineer | `ecc:python-reviewer` + `ecc:code-reviewer` | The Validate phase of every milestone |
| Design-History Documentation Specialist | `general-purpose` | ASSUMPTIONS.md, milestone status and links |

| Phase | Owner | Output | Gate passes when |
|---|---|---|---|
| 1. Identify | Product Manager | Requirements, each with a measurable acceptance criterion | Sponsor approves requirements + design spec (G1) |
| 2. Design | Signal-Chain Systems Engineer → the owning engineer(s) | Design spec with requirement → file → test table; then code and unit tests (P2–P4) | Unit tests pass (G2) |
| 3. Validate | Signal QA / Verification Engineer | pytest, section 14 check, traceability, review findings | Every requirement tested; no blocking finding (G3) |
| 4. Evaluate | Evaluation & Statistics Scientist (+ Integration & Real-time Test Engineer in M8–M10) | Measured value and verdict per acceptance criterion; before/after evidence in each stage folder's `results/` | Every criterion has a number and a verdict (G4) |
| 5. Refine | Product Manager; Design-History Documentation Specialist for close-out | Accept / fix / rework / re-identify per requirement; ASSUMPTIONS.md, LOGS.md and links updated | All accepted or sent back (G5) |

**Agent role prompts, gates and refine rules are locked** in [Documentation/AGENT_ROLES.md](Documentation/AGENT_ROLES.md).
- No agent, the Product Manager included, changes a role prompt, adds or removes a role, or changes a role's tools or scope **without stopping and asking the Sponsor (the user) first**.
- To ask, show the old text, the new text and the reason. Approved changes go in that file's change log.

**Always stop and ask the Sponsor (the user):**
- before building each milestone (show its requirements and design spec, G1);
- on any item in [section 17](#17-open-decisions);
- before any change to a role prompt;
- before any deviation from this file.

### P2. Code organised by category
Never put everything in one file. Code is split by category and sub-category ([section 12](#12-folder-layout)). Generic filters live once in `source_code/common/`; each signal category calls them with its own settings from `config/session.yaml`.

### P3. Readable names
- No single-letter names, loop indices included: `channel_idx`, not `i`.
- Units go in the name: `freq_hz`, `sampling_rate_hz`, `window_length_s`, `emg_biceps_uv`, `fatigue_score`, `fusion_weight_alpha`, `knn_neighbour_count`.
- Every tunable number lives in `config/session.yaml`, never in the code.

### P4. Each function explains itself
- **Docstring:** purpose, inputs with units, output, and the assumption IDs it relies on.
- **Step comments:** the body is split into commented blocks (`# Step 1: ...`). A long step becomes its own small helper function.
- **References:** a comment cites the process-flow stage (e.g. `# Flow 7.6, stage 7`) and the paper equation where one applies.

### P5. Validate every stage and log every assumption
- **Validation:** each stage has one check ([section 14](#14-validation-check-per-stage)): a unit test on a known signal plus a run on simulator data.
- **Assumption log:** every assumption goes into [Documentation/ASSUMPTIONS.md](Documentation/ASSUMPTIONS.md) as a row: ID | assumption | used in (relative hyperlink to the file or folder) | why | how validated | if it fails | status.
- **In the code:** the code cites the assumption as `# ASSUMPTION A07 → Documentation/ASSUMPTIONS.md#a07`. A new assumption is logged before its code is merged.

## 4. Hardware and electrodes

| Signal | Device | Electrodes | Sites | Rate | Used for |
|---|---|---|---|---|---|
| EEG | g.tec **g.Nautilus PRO**, base station 16 Flexible (specs from memory, check the manual: A23) | **16 active** + reference (earlobe) + ground | FC3, FC1, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4 | 500 Hz | All 16 go to the EEG decoder. C3 alone gives the fatigue ERD |
| EMG | **Separate device**, model open (section 17) | **5**: 2 on the biceps (bipolar), 2 on the triceps (bipolar), 1 reference on bone | Biceps brachii, triceps brachii | ≥ 1000 Hz | 2 channels feed both the EMG decoder and the fatigue features |
| Sync | LSL (Lab Streaming Layer); markers through the g.Nautilus DIGITAL IN or a software marker stream | | | | One clock for EEG, EMG and markers |

- **Electrodes vs features:** features are numbers computed from the recorded channels and need no extra electrodes.
- **Why EMG is on a separate device:** the g.Nautilus maximum of 500 Hz only captures frequencies up to 250 Hz, but MNF/MDF need 20–450 Hz.
- **Arm:** right, dominant (A24), so C3 is the contralateral site. For the left arm, use C4.

## 5. Datasets
Order of use: simulator → public elbow datasets → own recordings (later). Garro 2025 is excluded: its task is anterior reaching, not elbow flexion–extension.

| # | Dataset | Actions | Signals | Labels | Used for | Barrier |
|---|---|---|---|---|---|---|
| 1 | Synthetic simulator | Cued rest / flexion / extension; fatiguing sets with known F(t) | EEG + EMG from the model equations | rest / flex / ext, true F, Borg derived from F | Verifying that every stage recovers known values | Proves the code, not the method; never reported as a result |
| 2 | Biomed_SPC (Galdieri 2025), 9 subjects, https://doi.org/10.17632/zmrbzpnggr.1 | Elbow flexion and extension, right arm; active, resistive (1.4 kg), each with voluntary SMR modulation; trial = 2 s fixation, 3 s cue, 1–2 s pause | EEG 28 ch (26 named) at 250 Hz; HD-sEMG 32-electrode grid, **right biceps only**, 2000 Hz; wrist IMU 100 Hz | Flexion / extension; NASA-TLX per condition | Developing both decoders; replay-latency tests | No triceps (biceps-only EMG features; grid averaged to 1 channel); rest from fixation or pause periods; no per-window fatigue labels |
| 3 | Kueper 2024, 8 subjects, https://doi.org/10.5281/zenodo.8345429 | Elbow flexion and extension, right arm, moved by an active orthosis that introduces torque errors | EEG 64 ch at 500 Hz; EMG 8 bipolar ch at 1000 Hz (biceps, triceps lateral and long head, flexor digitorum, both arms) | S64 flexion start, S32 extension start, S96 error | Second decoder test, with biceps **and** triceps | Orthosis-driven, so EMG is weaker; no fatigue labels |
| 4 | Own recordings (later) | Calibration (rest / flex / ext), fatiguing sets to Borg ≥ 8, recovery sets | 16-ch EEG + 2-ch EMG ≥ 1000 Hz | rest / flex / ext; Borg CR-10 per set | **Only data that can train and test the fatigue branch, α fusion and deliverables 2–5** | After ethics approval and hardware |

Public-data results are development checks, not project results. The paper's own data is not public; its 88.2% fatigue accuracy is a benchmark only.

## 6. System overview

```
                EEG (16 channels, 500 Hz)          EMG (biceps + triceps, ≥ 1000 Hz)
                          └───────────────┬───────────────┘
                                          ▼
                         SHARED PRE-PROCESSING (filters, artefact flags)
                 ┌────────────────────────┴─────────────────────────┐
                 ▼                                                  ▼
   ACTIVITY BRANCH: WHAT is the arm doing?          FATIGUE BRANCH: HOW TIRED is the person?
   EEG decoder (FBCSP + SVM) → P_EEG(rest,flex,ext)  fatigue features → k-NN score f (Eq. 3)
   EMG decoder (TD features + SVM) → P_EMG(...)      f → level (0.33 / 0.66)
                 │                                   f → α = 0.2 + 0.6 f (Eq. 4)
                 └────────────────┬─────────────────────────┘
                                  ▼
            FUSION (Eq. 2, per class): P_fused(c) = (1 − α)·P_EMG(c) + α·P_EEG(c)
                                  ▼
            DECISION (argmax, 3-window vote) → DIGITAL TWIN + DASHBOARD + DATABASE
```

| Part | Role | Deliverables |
|---|---|---|
| EEG decoder | Classifies rest / flexion / extension from the brain signal | 1; EEG side of 2 |
| EMG decoder | Classifies rest / flexion / extension from the muscle signal | 1; EMG side of 2 |
| Fatigue branch | Fatigue score f and level; f also sets how much EEG is trusted | 3, 4, 5 |
| Fusion | Combines both decoders, weighted by fatigue | 1, 2 |
| Twin, dashboard, database | Shows, alerts, stores each session | 4, 7 (stretch 5, 6, 8) |

**Note for deliverable 2:** α comes from a formula, so EEG "dominance" at high fatigue is built in by design. Dominance is therefore measured separately: each decoder's accuracy at each fatigue level, and the paper's α against a fixed α = 0.5.

## 7. Process flows

### 7.1 Whole system
```
Mode: One piece of work  (source: this masterplan)

                 WHOLE SYSTEM
                 ────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Recognise rest / flexion / extension and classify fatigue
   • (low / moderate / high) per window; feed back through the twin
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. ASSUMPTION                │   ← not in code; all steps below depend on it
 └──────────────┬───────────────┘
   • Rules of section 9 and constants of section 11 hold
   • Assumptions A1-A25 (Documentation/ASSUMPTIONS.md)
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. ACQUISITION               │   ← flow 7.2
 └──────────────┬───────────────┘
   • 16-ch EEG (500 Hz) + 2-ch EMG (>= 1000 Hz) + markers on one LSL clock
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. PRE-PROCESSING            │   ← flows 7.3, 7.5
 └──────────────┬───────────────┘
   • Notch + band-pass, re-reference, artefact flags, sliding windows
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. ACTIVITY DECODING         │   ← flows 7.4, 7.5; parallel with 6
 └──────────────┬───────────────┘
   • EEG decoder -> P_EEG(rest, flex, ext)
   • EMG decoder -> P_EMG(rest, flex, ext)
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. FATIGUE ESTIMATION        │   ← flow 7.6
 └──────────────┬───────────────┘
   • k-NN fatigue score f (Eq. 3) -> level; alpha = 0.2 + 0.6 f (Eq. 4)
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. FUSION AND DECISION       │   ← flow 7.7
 └──────────────┬───────────────┘
   • P_fused(c) = (1 - alpha) P_EMG(c) + alpha P_EEG(c); argmax; 3-vote
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. TWIN AND DASHBOARD        │   ← flow 7.8
 └──────────────┬───────────────┘
   • Virtual arm, live traces, fatigue level, alerts
                │
                ▼
 ┌──────────────────────────────┐
 │ 9. DATABASE AND REPORT       │   ← flow 7.9
 └──────────────┬───────────────┘
   • Session summaries, onset latency, lifetime report
                │
                ▼
 ┌──────────────────────────────┐
 │ 10. EVALUATION               │   ← flow 7.10; offline
 └──────────────┬───────────────┘
   • Metrics per deliverable, dominance by fatigue level, statistics
                │
                ▼
 ┌──────────────────────────────┐
 │ 11. RESULT                   │
 └──────────────────────────────┘
   • Deliverables 1, 2, 3, 4, 7 (core); 5, 6, 8 (stretch)
```

### 7.2 Acquisition and synchronisation
```
Mode: One piece of work

                 ACQUISITION AND SYNCHRONISATION
                 ───────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • EEG, EMG and markers on one clock, live or from files
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. ASSUMPTION                │   ← not in code; all steps below depend on it
 └──────────────┬───────────────┘
   • A5 one shared LSL clock; A23 g.Nautilus specs (16 ch, 500 Hz)
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. EEG STREAM                │   ← source_code/acquisition/lsl_eeg_stream.py
 └──────────────┬───────────────┘
   • 16 channels at 500 Hz from g.Nautilus PRO (g.tec LSL app)
   Method:  pylsl StreamInlet; channel names checked against config
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. EMG STREAM                │   ← source_code/acquisition/lsl_emg_stream.py
 └──────────────┬───────────────┘
   • 2 bipolar channels (biceps, triceps) at >= 1000 Hz
   Method:  pylsl StreamInlet; rate checked >= 1000 Hz or stop
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. MARKERS                   │   ← source_code/acquisition/lsl_markers.py
 └──────────────┬───────────────┘
   • Cue (rest / flexion / extension), set start / end, Borg rating
   • From base-station DIGITAL IN or a software marker stream
   Method:  pylsl
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. FILE REPLAY               │   ← source_code/acquisition/file_replay.py; simulator, public data, recordings
 └──────────────┬───────────────┘
   • Streams stored files at real speed through the same LSL path
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. SESSION RECORDING         │   ← source_code/datasets/session_recording.py
 └──────────────┬───────────────┘
   • One object: signal arrays, sampling rates, channel names, markers
   Method:  Python dataclass
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. RESULT                    │
 └──────────────────────────────┘
   • Time-aligned EEG, EMG and markers for every later stage
```

### 7.3 EEG pre-filter
```
Mode: One piece of work

                 EEG PRE-FILTER
                 ──────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Clean, windowed EEG for the decoder and for ERD
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. NOTCH FILTER              │   ← source_code/common/notch_filter.py, called by source_code/eeg/prefilter/eeg_prefilter.py
 └──────────────┬───────────────┘
   • Removes 50 Hz mains (quality factor 30)
   Method:  scipy iirnotch; zero-phase offline, causal live
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. BAND-PASS FILTER          │   ← source_code/common/bandpass_filter.py
 └──────────────┬───────────────┘
   • Keeps 4-40 Hz
   Method:  Butterworth order 4 (sos)
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. RE-REFERENCE              │   ← source_code/eeg/prefilter/common_average_reference.py
 └──────────────┬───────────────┘
   • Subtracts the mean of the 16 channels
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. ARTEFACT FLAGS            │   ← source_code/eeg/prefilter/artefact_flags.py
 └──────────────┬───────────────┘
   • Flat channel: SD < 0.5 uV; blink / jaw: |amplitude| > 100 uV
   • Flagged windows are dropped
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. WINDOWING                 │   ← source_code/common/sliding_windows.py
 └──────────────┬───────────────┘
   • Decoder: 500 ms window, 125 ms step
   • ERD for fatigue: 1 s window, 0.5 s step
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. RESULT                    │
 └──────────────────────────────┘
   • Clean EEG windows
```

### 7.4 EEG decoder
```
Mode: One piece of work

                 EEG DECODER (FBCSP + ONE-VS-REST SVM)
                 ─────────────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • P_EEG(rest), P_EEG(flexion), P_EEG(extension) every 125 ms
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. ASSUMPTION                │   ← not in code; all steps below depend on it
 └──────────────┬───────────────┘
   • Movement lowers mu/beta power over the motor cortex (ERD)
   • A20 three classes above chance; A22 500 ms window
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. TRAINING DATA             │   ← calibration block of each session
 └──────────────┬───────────────┘
   • ~40 cued trials, cut into windows; label = cue
   • Movement windows start at EMG onset
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. FILTER BANK               │   ← source_code/eeg/fbcsp/filter_bank.py
 └──────────────┬───────────────┘
   • 9 bands: 4-8, 8-12, ..., 36-40 Hz
   Method:  Butterworth order 4 per band
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. CSP ONE-VS-REST           │   ← source_code/eeg/fbcsp/csp_spatial_filters.py
 └──────────────┬───────────────┘
   • Per class c and band: solve Sigma_c w = lambda Sigma_not_c w
   • Keep 2 largest + 2 smallest lambda -> 4 filters
   Method:  scipy.linalg.eigh (generalised)
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. LOG-VARIANCE FEATURES     │   ← source_code/eeg/fbcsp/log_variance_features.py
 └──────────────┬───────────────┘
   • g_j = log(var(w_j' X) / sum var); 9 x 4 = 36 per class model
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. FEATURE SELECTION         │   ← source_code/eeg/fbcsp/mutual_info_selection.py
 └──────────────┬───────────────┘
   • Keep the 8 features with highest mutual information
   Method:  sklearn mutual_info_classif
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. SVM AND PLATT             │   ← source_code/eeg/classifier/eeg_svm_one_vs_rest.py
 └──────────────┬───────────────┘
   • One linear SVM per class -> Platt probability
   • Divide by the sum so the 3 values sum to 1
   Method:  sklearn SVC(kernel='linear') + CalibratedClassifierCV(method='sigmoid')
                │
                ▼
 ┌──────────────────────────────┐
 │ 9. RESULT                    │
 └──────────────────────────────┘
   • P_EEG vector (3 values, sum 1)
```

**EEG decoder method in detail**
1. Normalised covariance of a window X (16 × samples): C = XXᵀ / tr(XXᵀ), averaged over training windows to give Σ_c and Σ_not-c.
2. CSP solves Σ_c w = λ Σ_not-c w. The largest λ give filters strong in class c; the smallest give filters weak in c.
3. Feature: g_j = log( var(w_jᵀX) / Σ_l var(w_lᵀX) ). The log makes the features roughly Gaussian.
4. Mutual information I(g_j; y) = H(y) − H(y | g_j) ranks the features; the best 8 are kept per class model, which guards against over-fitting on about 40 trials.
5. Platt scaling: P(c) = 1 / (1 + e^(A·s_c + B)), with A and B fitted on calibration data. The three values are divided by their sum.
6. Expected behaviour: rest vs movement is good (strong ERD); flexion vs extension is weak and possibly near chance (A20, fallback in 7.7).

### 7.5 EMG pre-filter and decoder
```
Mode: One piece of work

                 EMG PRE-FILTER AND DECODER
                 ──────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • P_EMG(rest), P_EMG(flexion), P_EMG(extension) every 125 ms
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. ASSUMPTION                │   ← not in code; all steps below depend on it
 └──────────────┬───────────────┘
   • A7 EMG at >= 1000 Hz; triceps active in extension (posture rule)
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. PRE-FILTER                │   ← source_code/emg/prefilter/emg_prefilter.py -> source_code/common/
 └──────────────┬───────────────┘
   • Band-pass 20-450 Hz (Butterworth order 4), notch 50 Hz
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. WINDOWING                 │   ← source_code/common/sliding_windows.py
 └──────────────┬───────────────┘
   • 250 ms window, 125 ms step
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. ACTIVITY FEATURES         │   ← source_code/emg/activity_features/
 └──────────────┬───────────────┘
   • MAV, RMS, WL, ZC, SSC per muscle (10)
   • + co-activation MAV_bic / (MAV_bic + MAV_tri) = 11
   Method:  amplitude_features.py, count_features.py, coactivation_ratio.py
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. NORMALISATION             │   ← source_code/common/feature_scaling.py
 └──────────────┬───────────────┘
   • MAV, RMS, WL divided by rest value; z-score fitted on training only
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. SVM AND PLATT             │   ← source_code/emg/classifier/emg_svm_one_vs_rest.py
 └──────────────┬───────────────┘
   • Linear SVM one-vs-rest -> Platt -> normalise to sum 1
   • Baselines for report: rule-based, LDA, k-NN
   Method:  sklearn
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. RESULT                    │
 └──────────────────────────────┘
   • P_EMG vector (3 values, sum 1)
```

**EMG features** (N samples x₁ … x_N in a 250 ms window, per muscle)

| Feature | Code name | Formula | Measures |
|---|---|---|---|
| MAV | `mav_uv` | (1/N) Σ \|x_n\| | Contraction strength |
| RMS | `rms_uv` | √((1/N) Σ x_n²) | Signal power |
| WL | `waveform_length_uv` | Σ \|x_{n+1} − x_n\| | Amplitude and frequency together |
| ZC | `zero_crossing_count` | count of x_n·x_{n+1} < 0 with \|x_n − x_{n+1}\| ≥ T | Frequency content |
| SSC | `slope_sign_change_count` | count of (x_n − x_{n−1})(x_n − x_{n+1}) ≥ T | Frequency content |
| Co-activation | `coactivation_ratio` | MAV_bic / (MAV_bic + MAV_tri) | Near 1 = flexion, near 0 = extension |

T (`count_threshold_uv`) = 3 × rest SD. In total: 5 features × 2 muscles + 1 ratio = 11 features.

### 7.6 Fatigue branch
```
Mode: One piece of work

                 FATIGUE BRANCH (PAPER EQ. 3-4 + ERD)
                 ────────────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Fatigue score f in [0, 1], fatigue level and alpha every 0.5 s
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. ASSUMPTION                │   ← not in code; all steps below depend on it
 └──────────────┬───────────────┘
   • A8 features change with fatigue; A9 similar features = similar fatigue
   • A13 Borg band mapping; A14 all 3 levels in training
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. FRESH BASELINE            │   ← source_code/fatigue/baseline_ratio.py
 └──────────────┬───────────────┘
   • Mean of each feature over the calibration block of the same session
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. FATIGUE FEATURES          │   ← source_code/emg/fatigue_features/, source_code/eeg/erd/
 └──────────────┬───────────────┘
   • EMG: MNF, MDF, RMS, ZCR, MDF slope (mean of biceps, triceps)
   • EEG: ERD at C3; 1 s window at mid-flexion
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. RATIO AND SCALING         │   ← baseline_ratio.py, source_code/common/feature_scaling.py
 └──────────────┬───────────────┘
   • Each feature / its fresh baseline, then z-score (training mean, SD)
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. TRAINING SET              │   ← source_code/fatigue/borg_labels.py; session 1 only
 └──────────────┬───────────────┘
   • Label y = 0 / 0.5 / 1 from Borg 0-3 / 4-6 / 7-10
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. k-NN FATIGUE SCORE        │   ← source_code/fatigue/knn_fatigue_score.py
 └──────────────┬───────────────┘
   • f = sum(y_i / (d_i + eps)) / sum(1 / (d_i + eps))
   • k = 5, Euclidean distance, eps = 0.01 (paper Eq. 3)
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. FATIGUE LEVEL             │   ← source_code/fatigue/fatigue_levels.py
 └──────────────┬───────────────┘
   • low f < 0.33; moderate 0.33-0.66; high f >= 0.66
   • Displayed level = majority of last 3 windows
                │
                ▼
 ┌──────────────────────────────┐
 │ 9. PREDICTION                │   ← source_code/fatigue/fatigue_prediction.py
 └──────────────┬───────────────┘
   • Reps to high = (0.66 - f) / slope, if slope > 0
   • Rest to low = first recovery set with f < 0.33
                │
                ▼
 ┌──────────────────────────────┐
 │ 10. RESULT                   │
 └──────────────────────────────┘
   • f, level, alpha input, countdown, rest time
```

**Worked example:** see the fatigue model doc's "Calculation example" tab. For W2, f = 2.343 / 6.525 = 0.359, which is moderate; α = 0.415. This is the M6 acceptance test.

### 7.7 Fusion and decision
```
Mode: One piece of work

                 FUSION AND DECISION (PAPER EQ. 2, THREE CLASSES)
                 ────────────────────────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • One action (rest / flexion / extension) every 125 ms
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. FUSION WEIGHT             │   ← source_code/fusion/fusion_weight.py
 └──────────────┬───────────────┘
   • alpha = 0.2 + 0.6 x f (latest f; paper Eq. 4)
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. EEG FALLBACK CHECK        │   ← source_code/fusion/fused_decision.py; only if A20 fails
 └──────────────┬───────────────┘
   • If session-1 EEG flexion-vs-extension accuracy < 60%:
   • P_EEG(move) split by the EMG flex : ext ratio
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. PER-CLASS FUSION          │   ← source_code/fusion/fused_decision.py
 └──────────────┬───────────────┘
   • P_fused(c) = (1 - alpha) P_EMG(c) + alpha P_EEG(c)
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. DECISION                  │   ← source_code/fusion/fused_decision.py
 └──────────────┬───────────────┘
   • Class with the highest P_fused
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. SMOOTHING                 │   ← source_code/fusion/majority_vote.py
 └──────────────┬───────────────┘
   • Majority vote over the last 3 decisions
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. RESULT                    │
 └──────────────────────────────┘
   • Action label + P_fused per window
```

**Worked example** (α = 0.415): P_EMG = (0.10, 0.65, 0.25), P_EEG = (0.05, 0.75, 0.20), in the order rest, flexion, extension. P_fused = (0.079, 0.692, 0.229), so the decision is flexion. This is the M7 acceptance test.

### 7.8 Digital twin and operator dashboard
```
Mode: One piece of work

                 DIGITAL TWIN AND OPERATOR DASHBOARD
                 ───────────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Show the result and alert in real time (deliverable 7)
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. REAL-TIME PIPELINE        │   ← source_code/twin/realtime_pipeline.py
 └──────────────┬───────────────┘
   • step(): filters -> windows -> features -> decoders
   • -> fatigue -> fusion -> vote; latency logged
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. TWIN VIEW                 │   ← source_code/twin/twin_view.py
 └──────────────┬───────────────┘
   • 2D virtual arm: current action, fatigue colour
   Method:  PySide6 + pyqtgraph (open decision)
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. OPERATOR DASHBOARD        │   ← source_code/twin/operator_dashboard.py
 └──────────────┬───────────────┘
   • Live EEG / EMG traces, action, f, level, alpha
   • Signal-quality flags, alert log
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. ALERTS                    │   ← source_code/twin/alerts.py
 └──────────────┬───────────────┘
   • Rest alert at high fatigue; signal-quality alert
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. RESULT                    │
 └──────────────────────────────┘
   • Live twin and dashboard, end-to-end latency < 500 ms
```

### 7.9 Session database and lifetime report
```
Mode: One piece of work

                 SESSION DATABASE AND LIFETIME REPORT
                 ────────────────────────────────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Compare sessions over time (deliverable 4)
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. SESSION DATABASE          │   ← source_code/report/session_database.py
 └──────────────┬───────────────┘
   • SQLite: participants (coded ID), sessions, sets, per-set summaries
   Method:  sqlite3
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. ONSET LATENCY             │   ← source_code/coupling/onset_latency.py
 └──────────────┬───────────────┘
   • dt = t_EMG_onset - t_ERD_onset per repetition
   • EMG onset: > rest mean + 3 SD for 50 ms
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. SESSION SUMMARY           │   ← source_code/report/lifetime_report.py
 └──────────────┬───────────────┘
   • Reps to high, rest time, latency trend, f and alpha trend
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. LLM TEXT                  │   ← source_code/report/llm_provider.py, number_checker.py; stretch
 └──────────────┬───────────────┘
   • Numbers only from the database; checker blocks mismatches
   • Operator approves before the user sees it
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. RESULT                    │
 └──────────────────────────────┘
   • Lifetime report (deliverable 4); feedback report (8, stretch)
```

### 7.10 Evaluation
```
Mode: One piece of work

                 EVALUATION
                 ──────────

 ┌──────────────────────────────┐
 │ 1. GOAL                      │
 └──────────────┬───────────────┘
   • Measure each deliverable without train / test leakage
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. SPLITS                    │   ← source_code/evaluation/time_ordered_split.py
 └──────────────┬───────────────┘
   • Decoders: calibration block -> fatigue block, same session
   • Fatigue: session 1 -> sessions 2-3; LOSO when n allows
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. METRICS                   │   ← source_code/evaluation/classification_metrics.py
 └──────────────┬───────────────┘
   • Accuracy, per-class F1, macro F1, confusion matrix, delay
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. DOMINANCE BY LEVEL        │   ← source_code/evaluation/dominance_by_level.py
 └──────────────┬───────────────┘
   • EMG-only vs EEG-only accuracy at each fatigue level
   • Paper alpha vs fixed alpha = 0.5
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. STATISTICS                │   ← source_code/evaluation/statistics_tests.py
 └──────────────┬───────────────┘
   • Spearman f vs Borg; Friedman across levels
   • Wilcoxon fused vs EMG-only per participant
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. RESULT                    │
 └──────────────────────────────┘
   • <stage folder>/results/<NN_stage>/<data source>/: figures, summary, config used
   • Whole-system runs: one row in Documentation/LOGS.md
```

## 8. Variable dictionary
"config" = set in `config/session.yaml`; "computed" = produced at run time.

| Code name | Symbol | Meaning | Unit / value | Set by | File |
|---|---|---|---|---|---|
| `eeg_sampling_rate_hz` | fs_EEG | EEG sampling rate | 500 Hz | config | source_code/acquisition/lsl_eeg_stream.py |
| `emg_sampling_rate_hz` | fs_EMG | EMG sampling rate | ≥ 1000 Hz | config | source_code/acquisition/lsl_emg_stream.py |
| `eeg_channel_names` | — | 16 EEG sites | list | config | source_code/acquisition/lsl_eeg_stream.py |
| `notch_freq_hz` | — | Mains frequency | 50 Hz | config | source_code/common/notch_filter.py |
| `notch_quality_factor` | Q | Notch sharpness | 30 | config | source_code/common/notch_filter.py |
| `eeg_bandpass_freq_hz` | — | EEG band-pass | [4, 40] Hz | config | source_code/eeg/prefilter/eeg_prefilter.py |
| `emg_bandpass_freq_hz` | — | EMG band-pass | [20, 450] Hz | config | source_code/emg/prefilter/emg_prefilter.py |
| `filter_order` | — | Butterworth order | 4 | config | source_code/common/bandpass_filter.py |
| `eeg_flat_sd_uv` | — | Flat-channel limit | 0.5 µV | config | source_code/eeg/prefilter/artefact_flags.py |
| `eeg_artefact_amplitude_uv` | — | Blink / jaw limit | 100 µV | config | source_code/eeg/prefilter/artefact_flags.py |
| `eeg_window_length_s` | — | EEG decoder window | 0.5 s | config | source_code/common/sliding_windows.py |
| `emg_window_length_s` | — | EMG decoder window | 0.25 s | config | source_code/common/sliding_windows.py |
| `activity_step_s` | — | Decoder step | 0.125 s | config | source_code/common/sliding_windows.py |
| `fatigue_window_length_s` | — | Fatigue feature window | 1.0 s | config | source_code/common/sliding_windows.py |
| `fatigue_step_s` | — | Fatigue step | 0.5 s | config | source_code/common/sliding_windows.py |
| `fbcsp_bands_freq_hz` | b | Filter-bank bands | 9 bands, 4–40 Hz | config | source_code/eeg/fbcsp/filter_bank.py |
| `csp_filters_per_end` | m | CSP filters kept from each end | 2 | config | source_code/eeg/fbcsp/csp_spatial_filters.py |
| `eeg_window_signal` | X | One EEG window | 16 × samples, µV | computed | source_code/eeg/fbcsp/ |
| `class_covariance` | Σ_c | Mean normalised covariance of class c | matrix | computed | source_code/eeg/fbcsp/csp_spatial_filters.py |
| `spatial_filter_weights` | w | CSP filter | vector | computed | source_code/eeg/fbcsp/csp_spatial_filters.py |
| `log_variance_features` | g | CSP features | 36 per class model | computed | source_code/eeg/fbcsp/log_variance_features.py |
| `selected_feature_count` | — | Features kept by MI | 8 | config | source_code/eeg/fbcsp/mutual_info_selection.py |
| `svm_score` | s_c | SVM output for class c | — | computed | source_code/eeg/classifier/, source_code/emg/classifier/ |
| `platt_slope`, `platt_offset` | A, B | Platt parameters | — | computed | classifier files |
| `prob_eeg` | P_EEG(c) | EEG class probabilities | 3 values, sum 1 | computed | source_code/eeg/classifier/eeg_svm_one_vs_rest.py |
| `prob_emg` | P_EMG(c) | EMG class probabilities | 3 values, sum 1 | computed | source_code/emg/classifier/emg_svm_one_vs_rest.py |
| `mav_uv`, `rms_uv`, `waveform_length_uv` | MAV, RMS, WL | EMG amplitude features | µV | computed | source_code/emg/activity_features/amplitude_features.py |
| `zero_crossing_count`, `slope_sign_change_count` | ZC, SSC | EMG count features | count | computed | source_code/emg/activity_features/count_features.py |
| `count_threshold_uv` | T | ZC / SSC noise threshold | 3 × rest SD | computed | source_code/emg/activity_features/count_features.py |
| `coactivation_ratio` | — | Biceps share of MAV | 0–1 | computed | source_code/emg/activity_features/coactivation_ratio.py |
| `mean_freq_hz`, `median_freq_hz` | MNF, MDF | EMG spectral features | Hz | computed | source_code/emg/fatigue_features/spectral_features.py |
| `mdf_slope_hz_per_s` | β_MDF | MDF trend | Hz/s | computed | source_code/emg/fatigue_features/mdf_slope.py |
| `zero_crossing_rate_per_s` | ZCR | Zero crossings per second | 1/s | computed | source_code/emg/fatigue_features/zero_crossing_rate.py |
| `rest_band_power`, `move_band_power` | P_rest, P_move | mu/beta power at C3 | µV² | computed | source_code/eeg/erd/erd_band_power.py |
| `erd_ratio` | ERD | (P_rest − P_move) / P_rest | ratio | computed | source_code/eeg/erd/erd_band_power.py |
| `fresh_baseline_value` | x₀ | Feature mean over calibration block | feature unit | computed | source_code/fatigue/baseline_ratio.py |
| `feature_ratio` | x / x₀ | Feature relative to fresh | ratio | computed | source_code/fatigue/baseline_ratio.py |
| `training_mean`, `training_sd` | μ, σ | Scaling parameters (training only) | — | computed | source_code/common/feature_scaling.py |
| `scaled_feature` | x̃ | z-scored feature | — | computed | source_code/common/feature_scaling.py |
| `borg_rating` | r | Borg CR-10 after a set | 0–10 | marker | source_code/fatigue/borg_labels.py |
| `fatigue_label` | y | Training label | 0 / 0.5 / 1 | computed | source_code/fatigue/borg_labels.py |
| `knn_neighbour_count` | k | Neighbours | 5 | config | source_code/fatigue/knn_fatigue_score.py |
| `distance_epsilon` | ε | Divide-by-zero guard | 0.01 | config | source_code/fatigue/knn_fatigue_score.py |
| `neighbour_distance` | d_i | Euclidean distance to neighbour i | — | computed | source_code/fatigue/knn_fatigue_score.py |
| `fatigue_score` | f | k-NN fatigue score | 0–1 | computed | source_code/fatigue/knn_fatigue_score.py |
| `level_cutoff_low`, `level_cutoff_high` | θ₁, θ₂ | Level cut-offs | 0.33, 0.66 | config | source_code/fatigue/fatigue_levels.py |
| `fatigue_level` | — | low / moderate / high | label | computed | source_code/fatigue/fatigue_levels.py |
| `alpha_intercept`, `alpha_slope` | — | Eq. 4 coefficients | 0.2, 0.6 | config | source_code/fusion/fusion_weight.py |
| `fusion_weight_alpha` | α | EEG weight | 0.2–0.8 | computed | source_code/fusion/fusion_weight.py |
| `prob_fused` | P_fused(c) | Fused class probabilities | 3 values, sum 1 | computed | source_code/fusion/fused_decision.py |
| `eeg_fallback_accuracy_min` | — | EEG flexion-vs-extension accuracy below which the fallback is used | 0.60 | config | source_code/fusion/fused_decision.py |
| `vote_window_count` | — | Decisions in the majority vote | 3 | config | source_code/fusion/majority_vote.py |
| `action_label` | — | Final action | rest / flexion / extension | computed | source_code/fusion/majority_vote.py |
| `fatigue_slope_per_rep` | — | Rise in f per repetition (last 10) | 1/rep | computed | source_code/fatigue/fatigue_prediction.py |
| `reps_to_high` | n_high | (θ₂ − f) / slope | repetitions | computed | source_code/fatigue/fatigue_prediction.py |
| `rest_to_low_min` | — | Shortest recovery rest with f < θ₁ | min | computed | source_code/fatigue/fatigue_prediction.py |
| `emg_onset_sd_multiplier`, `emg_onset_min_duration_s` | — | EMG onset rule | 3, 0.05 s | config | source_code/coupling/onset_latency.py |
| `erd_onset_drop_fraction` | — | ERD onset = C3 mu/beta 30% below rest | 0.30 | config | source_code/coupling/onset_latency.py |
| `onset_latency_s` | Δt | t_EMG onset − t_ERD onset | s | computed | source_code/coupling/onset_latency.py |
| `impedance_max_kohm` | — | EEG impedance limit | 10 kΩ | config | protocol check |
| `borg_stop_rating` | — | Stop the fatigue block (Borg 7 = high but acceptable; stop at 8) | 8 | config | protocol |
| `max_latency_ms` | — | Live latency limit | 500 ms | config | source_code/twin/realtime_pipeline.py |

## 9. Conditions, thresholds and decision rules

| Rule | Condition | Action | File |
|---|---|---|---|
| EMG rate check | `emg_sampling_rate_hz` < 1000 | Stop with an error | source_code/acquisition/lsl_emg_stream.py |
| EEG channel check | stream channels ≠ config list | Stop with an error | source_code/acquisition/lsl_eeg_stream.py |
| Impedance | any EEG electrode > 10 kΩ | Refit before recording | protocol |
| Artefact | channel SD < 0.5 µV, or \|amplitude\| > 100 µV | Drop the window | source_code/eeg/prefilter/artefact_flags.py |
| Blink check (evaluation only) | leftover blink > 0.10 of the blink at the eye, at any EEG site | Sponsor chooses ICA or EOG regression, offline only | source_code/evaluation/prefilter_checks.py (`blink_*` keys in config/session.yaml) |
| EMG onset | envelope > rest mean + 3 SD for ≥ 50 ms | Mark movement onset | source_code/coupling/onset_latency.py |
| ERD onset | C3 mu/beta power ≥ 30% below rest | Mark cortical onset | source_code/coupling/onset_latency.py |
| Load check | RMS up and MDF up together | Flag the window as extra load and leave it out of fatigue | source_code/emg/fatigue_features/ |
| Training labels | Borg 0–3 / 4–6 / 7–10 | y = 0 / 0.5 / 1 | source_code/fatigue/borg_labels.py |
| Fatigue level | f < 0.33 low; 0.33 ≤ f < 0.66 moderate; f ≥ 0.66 high | Level label | source_code/fatigue/fatigue_levels.py |
| Alternative cut-offs | 0.40 / 0.70 and 0.25 / 0.75 | Compared on session 1 only | source_code/evaluation/ |
| Fusion weight | always | α = 0.2 + 0.6 f | source_code/fusion/fusion_weight.py |
| EEG fallback | session-1 EEG flexion-vs-extension accuracy < 0.60 | EEG gives rest vs movement only; P_EEG(move) split by the EMG ratio | source_code/fusion/fused_decision.py |
| Decision | always | argmax P_fused, then 3-decision majority vote | source_code/fusion/ |
| Countdown | slope > 0 | Show reps to high = (0.66 − f) / slope | source_code/fatigue/fatigue_prediction.py |
| Rest alert | fatigue level = high | Alert on twin and dashboard | source_code/twin/alerts.py |
| Stop the fatigue block | Borg ≥ 8 (7 is high but acceptable), participant request, or pain | End the block | protocol |
| Latency | end-to-end > 500 ms | Log and flag the run | source_code/twin/realtime_pipeline.py |
| Leakage guard | any test window used in training or scaling | Fail the test | source_code/evaluation/time_ordered_split.py |

## 10. Sliding windows

| Window | Length | Step | Reason |
|---|---|---|---|
| EMG decoder | 250 ms | 125 ms (50%) | The paper's methods; fast enough for real time |
| EEG decoder | 500 ms | 125 ms, aligned with EMG | 250 ms is too few samples for stable CSP covariances; 250 vs 500 ms is tested on session 1 (A22) |
| Decision vote | last 3 decisions | every step | Removes flicker; adds about 250 ms |
| Fatigue features | 1 s | 0.5 s (50%) | Stable spectra (Welch, 256-sample segments) |
| Spectral phase | mid-flexion of each repetition | per repetition | Joint angle shifts MNF/MDF (A4) |
| Fatigue display | majority of last 3 fatigue windows | 0.5 s | Steady level on screen |
| End-to-end | < 500 ms | | Live requirement |

## 11. Experiment protocol and constants

**Test environments, in order**
1. Simulator through the full pipeline.
2. LSL replay of Biomed_SPC, Kueper, and later own files at real speed.
3. Live lab sessions over LSL.

**Stack:** Python 3.11+, numpy, scipy, mne, own CSP/FBCSP code, scikit-learn, pylsl, SQLite, pytest. Dashboard: PySide6 + pyqtgraph (open decision).

**Session protocol**
1. Fit the electrodes; EEG impedance < 10 kΩ.
2. 90 s of rest as the baseline.
3. Calibration: about 40 cued trials of rest / flexion / extension, with random rest lengths. This trains both decoders and gives the fresh baselines.
4. Fatigue block: sets of 10 repetitions at metronome pace, Borg CR-10 after each set. Borg 7 counts as high but the block continues; stop at Borg ≥ 8, at the participant's request, or on any pain.
5. Recovery block: rest for 1, 2 and 5 min, each followed by a 5-repetition test set.
6. Session 1 trains the fatigue k-NN and checks the cut-offs and α; sessions 2–3 are the test. Participants: 10–20 healthy adults, 2–3 sessions on different days.

**Always kept constant**
- **Load:** the same weight. **Pace:** a metronome, fixed per set.
- **Posture:** upper arm supported; horizontal-plane movement or resistance both ways, so the triceps works in extension. **Range of motion:** the same in every set.
- **Electrodes:** sites marked on the skin and reused on later days. **Arm:** the same arm every session.
- **Participant state:** no arm exercise on the day.
- **Instructions:** the same Borg wording each time.
- **Processing settings:** sampling rates, filters and windows never change.
- **Model settings:** k, the cut-offs and the α coefficients are fixed after session 1 and never tuned on test sessions.
- **Clock:** one LSL clock for everything.

## 12. Folder layout
The repository root is this folder (`FYP_V2/`).

```
FYP_V2/
  MASTERPLAN.md                 this file
  Documentation/ASSUMPTIONS.md  assumption log (P5)
  Documentation/AGENT_ROLES.md  locked agent prompts (P1)
  Documentation/LOGS.md         change log: every file/folder change (timestamp | file | what was done | changes inside the file | connected files | by)
  Documentation/Academic Paper/ thesis writing (chapters, figures, references)
  Documentation/References/     References.xlsx (reference list) + the papers as PDFs
  .gitignore                    keeps recordings/, raw-data files, .venv/, caches and secrets out of git
  pyproject.toml                pytest settings
  requirements.txt              pinned stack
  config/session.yaml           every tunable number (P3)
  config/simulator.yaml         simulator-only numbers (test data; Sponsor-approved at M1 G1)
  config/simulator_model.npz    simulator signals fitted to public data (statistics only, no raw signals; A27, A28)
  source_code/common/                   config_loader.py, notch_filter.py, bandpass_filter.py, sliding_windows.py, feature_scaling.py
  source_code/acquisition/              lsl_eeg_stream.py, lsl_emg_stream.py, lsl_markers.py, file_replay.py
  source_code/datasets/                 session_recording.py, biomed_spc_loader.py, kueper_loader.py
  source_code/datasets/simulator/       simulator_config.py, fatigue_curve.py, simulator_model.py, fit_simulator_model.py, emg_simulator.py, eeg_simulator.py, simulate_session.py
  source_code/eeg/prefilter/            eeg_prefilter.py, common_average_reference.py, artefact_flags.py
  source_code/eeg/fbcsp/                filter_bank.py, csp_spatial_filters.py, log_variance_features.py, mutual_info_selection.py
  source_code/eeg/erd/                  erd_band_power.py
  source_code/eeg/classifier/           eeg_svm_one_vs_rest.py
  source_code/emg/prefilter/            emg_prefilter.py
  source_code/emg/activity_features/    amplitude_features.py, count_features.py, coactivation_ratio.py
  source_code/emg/fatigue_features/     spectral_features.py, mdf_slope.py, zero_crossing_rate.py
  source_code/emg/classifier/           emg_svm_one_vs_rest.py
  source_code/fatigue/                  baseline_ratio.py, borg_labels.py, knn_fatigue_score.py, fatigue_levels.py, fatigue_prediction.py
  source_code/fusion/                   fusion_weight.py, fused_decision.py, majority_vote.py
  source_code/coupling/                 onset_latency.py
  source_code/evaluation/               time_ordered_split.py, classification_metrics.py, dominance_by_level.py, statistics_tests.py, prefilter_checks.py (M2)
  source_code/twin/                     realtime_pipeline.py, twin_view.py, operator_dashboard.py, alerts.py
  source_code/report/                   session_database.py, lifetime_report.py, llm_provider.py, number_checker.py
  apps/                         run_offline.py, run_replay.py, run_live.py
  tests/                        mirrors source_code/ (one test file per module), plus repo-level tests test_session_yaml.py, test_repository_layout.py
  recordings/                   raw data, git-ignored; participants coded P01, P02, ...
  source_code/<folder>/results/         per stage: <NN_stage>/<data source>/ before/after plots, summary.md, config_used.yaml (no top-level results/)
  remotion/                     stretch: guide video
```

## 13. Milestones
Each milestone runs the five phases of P1 (Identify → Design → Validate → Evaluate → Refine). Before building, the Product Manager shows the Sponsor (the user) the requirements and design spec and waits for an OK (G1). The Roles column names the owning engineers from the ownership map in [Documentation/AGENT_ROLES.md](Documentation/AGENT_ROLES.md); the Product Manager and the Signal-Chain Systems Engineer take part in every milestone, and the Design-History Documentation Specialist closes each one.

| ID | Milestone | Folders / files | Roles | Validation check | Done when |
|---|---|---|---|---|---|
| M0 | Scaffold | config/session.yaml, folder skeleton, config loader, .gitignore, pytest | Acquisition Engineer, Signal QA Engineer | Config loader rejects EMG < 1000 Hz and a wrong EEG channel list | pytest passes; config loads |
| M1 | Data | source_code/datasets/, source_code/datasets/simulator/, source_code/acquisition/file_replay.py | Acquisition Engineer, Signal QA Engineer, Evaluation Scientist | Simulator stores known F; loaders return the 16 chosen EEG sites and labelled trials; replay marker timing within 1 sample | Round-trip through SessionRecording |
| M2 | Pre-processing | source_code/common/, source_code/eeg/prefilter/, source_code/emg/prefilter/ | Acquisition Engineer (source_code/common/ first), then EEG Engineer ∥ EMG Engineer, Signal QA Engineer, Evaluation Scientist | 50 Hz sine attenuated ≥ 30 dB; in-band sine within 1 dB; correct window count and overlap; artefact flags fire on synthetic blinks | Tests pass |
| M3 | EMG features | source_code/emg/activity_features/, source_code/emg/fatigue_features/ | EMG Engineer, Signal QA Engineer, Evaluation Scientist | RMS of a sine = A/√2; MNF/MDF of a pure tone = that tone; co-activation ≈ 1 / 0 on synthetic flex / ext; MDF slope recovers a known trend | Tests pass |
| M4 | EEG features | source_code/eeg/fbcsp/, source_code/eeg/erd/ | EEG Engineer (can run ∥ M3), Signal QA Engineer, Evaluation Scientist | CSP separates simulated classes > 90%; ERD sign correct; selected features = 8 | Tests pass |
| M5 | Decoders | source_code/eeg/classifier/, source_code/emg/classifier/ | EEG Engineer ∥ EMG Engineer, Signal QA Engineer, Evaluation Scientist | Probabilities sum to 1; simulator accuracy above chance; Biomed_SPC flexion vs extension (development check) | Both decoders train and predict through one interface |
| M6 | Fatigue branch | source_code/fatigue/, source_code/common/feature_scaling.py | Fatigue & Fusion Engineer, Signal QA Engineer, Evaluation Scientist | Reproduces the calculation example (f = 0.359, α = 0.415); simulator Spearman(f, true F) > 0.8; levels and countdown correct | Tests pass; no test data in training or scaling |
| M7 | Fusion and decision | source_code/fusion/ | Fatigue & Fusion Engineer, Signal QA Engineer, Evaluation Scientist | Worked example (0.079, 0.692, 0.229); fallback triggers below 0.60; vote correct | Tests pass |
| M8 | Evaluation and latency | source_code/evaluation/, source_code/coupling/ | Evaluation Scientist (build), Signal QA Engineer, Real-time Test Engineer | Metrics match scikit-learn; permutation on random labels p > 0.05; leakage guard fails on overlap; onset latency recovers a simulated delay | `apps/run_offline.py` writes all result tables |
| M9 | Real-time pipeline, twin, dashboard | source_code/twin/, apps/run_replay.py, apps/run_live.py | Twin Engineer, Signal QA Engineer, Real-time Test Engineer, Evaluation Scientist | Replay of a full simulated session with latency < 500 ms, logged | Twin and dashboard run on replay |
| M10 | Database and lifetime report | source_code/report/ | Twin Engineer, Signal QA Engineer, Evaluation Scientist | Report regenerates identically from the database; checker rejects an altered number | Report produced from the database |
| S1–S4 | Stretch (after M10) | Training sequence (S1), Remotion video (S2), feedback report (S3), camera rep counting (S4) | as needed | per item | User approves each one |

**Status:** M0 done 2026-12-20 (132 tests pass). M1 done 2026-12-21 (255 tests pass; all 9 requirements met, [M1 report](source_code/datasets/results/01_data/M1_report.md)); reopened 2026-12-22: simulator signals now fitted to real people (revised REQ-M1-03/-04 accepted by the Sponsor). M2 done 2026-12-22 (331 tests pass; 10 of 10 requirements met, accepted by the Sponsor, [M2 report](source_code/evaluation/results/02_prefilter/M2_report.md)). M3–M10 and S1–S4 open.

## 14. Validation check per stage

| Flow stage | Check (unit test on a known signal + simulator run) |
|---|---|
| 7.2 Acquisition | Replayed markers line up with samples within 1 sample; rate and channel checks fire |
| 7.3 EEG pre-filter | 50 Hz removed (≥ 30 dB); 10 Hz sine kept (within 1 dB); CAR gives zero mean across channels; flags on synthetic artefacts |
| 7.4 EEG decoder | CSP eigenvalues sorted and filters normalised; simulated classes separated; probabilities sum to 1 |
| 7.5 EMG decoder | Feature formulas match hand values; probabilities sum to 1; rule-based baseline correct on synthetic signals |
| 7.6 Fatigue branch | Calculation example reproduced exactly; f rises with simulated F; Borg mapping correct |
| 7.7 Fusion | Worked example reproduced; α in [0.2, 0.8]; fallback path tested |
| 7.8 Twin | End-to-end latency < 500 ms on replay |
| 7.9 Report | Database round-trip; number checker blocks mismatches |
| 7.10 Evaluation | No overlap between train and test; metrics equal scikit-learn |

## 15. Assumptions
All assumptions (A1–A25), each with a link to the file or folder that depends on it, how it is validated and what happens if it fails, are in **[Documentation/ASSUMPTIONS.md](Documentation/ASSUMPTIONS.md)**. A new assumption is logged there before its code is merged (P5).

## 16. Limitations
1. No public dataset has fatigue labels. Until own data exists, the fatigue branch, α fusion and deliverables 2–5 are checked on the simulator only.
2. Neither public dataset matches the full setup: Biomed_SPC has no triceps, and Kueper movements are driven by an orthosis.
3. Small sample (10–20 people, 2–3 sessions): statistics are preliminary.
4. Healthy adults only.
5. Borg is subjective, and the band-to-label mapping is this project's own choice.
6. The base paper is weak: n = 5; a 200 Hz armband with a 150 Hz filter edge it cannot capture; inconsistent accuracy figures; α coefficients fitted to its own data.
7. α is set by formula, so dominance is built in; deliverable 2 uses the separate per-level test.
8. EEG flexion vs extension may be near chance; at high fatigue α = 0.8 could lower fused accuracy (fallback rule).
9. The 500 ms EEG window adds lag.
10. k-NN needs one labelled session per person (cold start), and accuracy may drift between days.
11. The ERD–fatigue link is the project's hypothesis; no confirmed source yet.
12. Spectral features also depend on joint angle, so windows must be phase-locked.
13. Hardware models are open and ethics approval may be late.
14. The twin monitors and gives feedback only; it gives no physical assistance.

## 17. Open decisions
Stop and ask the user before deciding any of these.

| Decision | Default allowed in tests and simulation only |
|---|---|
| EMG device model (must reach ≥ 1000 Hz, LSL output) | Simulated EMG at 1000 Hz |
| Confirm g.Nautilus PRO specs (500 Hz, DIGITAL IN, LSL app) against the manual | 500 Hz |
| Dashboard framework: PySide6 + pyqtgraph or Streamlit | PySide6 + pyqtgraph |
| Cloud LLM provider (prototype) and local model (final) | None until M10 |
| Movement posture: horizontal plane or two-way resistance | Horizontal plane |
| Number of participants and sessions | 10 participants × 3 sessions in simulation |
| Literature for the ERD–fatigue hypothesis (A8) | Treat as a hypothesis |

## 18. Start prompt for a new chat
Paste this into a new Claude Code chat opened in this folder:

```
You are the Product Manager for my final year project build. I am the Project Sponsor.
"EEG–EMG Hybrid Digital Twin for Elbow Flexion–Extension Recognition and Fatigue Level Classification".

1. Read MASTERPLAN.md, Documentation/ASSUMPTIONS.md, Documentation/AGENT_ROLES.md and Documentation/LOGS.md in full before anything else.
   MASTERPLAN.md is the single source of truth.
2. Follow the build protocols P1–P5 in MASTERPLAN.md section 3 exactly:
   the company team and its Identify → Design → Validate → Evaluate → Refine cycle, files organised by category, descriptive names with units,
   docstrings and step comments, a validation check for every stage, every assumption logged.
3. The agent role prompts in Documentation/AGENT_ROLES.md are locked. Stop and ask me before changing any of them.
4. Stop and ask me before building each milestone (show its requirements and design spec), on any open decision (section 17),
   and before any deviation from the masterplan.
5. Results on simulated or public data prove the code, not the method. Never report them as project results.
6. After each milestone: run pytest, show the output, update Documentation/ASSUMPTIONS.md and Documentation/LOGS.md, list what is still open.

Start with milestone M0.
```
