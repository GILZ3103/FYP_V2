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
| 7 | Operator dashboard | Core | Live signals, action, fatigue level, alerts; a separate subject screen with cues and the fatigue form | 7.8 | SUS score; latency < 500 ms |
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
| Integration & Real-time Test Engineer | `general-purpose` | Offline, replay and live runs; latency; `tests/end_to_end/` (whole-app tests) |
| Signal QA / Verification Engineer | `ecc:python-reviewer` + `ecc:code-reviewer` | The Validate phase of every milestone |
| Design-History Documentation Specialist | `general-purpose` | ASSUMPTIONS.md, milestone status and links |
| Interface Design Reviewer | `general-purpose` | Design briefs, check of each Claude Design export, screenshot review, SUS test (deliverable 7) |

| Phase | Owner | Output | Gate passes when |
|---|---|---|---|
| 1. Identify | Product Manager | Requirements, each with a measurable acceptance criterion | Sponsor approves requirements + design spec (G1) |
| 2. Design | Signal-Chain Systems Engineer → the owning engineer(s) | Design spec with requirement → file → test table; then code and unit tests (P2–P4) | Unit tests pass (G2) |
| 3. Validate | Signal QA / Verification Engineer | pytest, section 14 check, traceability, review findings | Every requirement tested; no blocking finding (G3) |
| 4. Evaluate | Evaluation & Statistics Scientist (+ Integration & Real-time Test Engineer in M8–M10) | Measured value and verdict per acceptance criterion; before/after evidence in each stage folder's `results/` | Every criterion has a number and a verdict (G4) |
| 5. Refine | Product Manager; Design-History Documentation Specialist for close-out | Accept / fix / rework / re-identify per requirement; ASSUMPTIONS.md, LOGS.md and links updated | All accepted or sent back (G5) |

**Sources:** research swarms find and check published evidence (`/research`, AGENT_ROLES.md section 8). Checked claims: [Documentation/References/EVIDENCE.md](Documentation/References/EVIDENCE.md); claims waiting for the Sponsor: [TO_REVIEW.md](Documentation/References/TO_REVIEW.md).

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
| EEG | g.tec **g.Nautilus PRO**, base station 16 Flexible (model confirmed from the device label, 2026-12-24; remaining specs: A23) | **16 active gel electrodes (g.SCARABEO)** + reference (earlobe) + ground | FC3, FC1, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4 | 500 Hz | All 16 go to the EEG decoder. C3 alone gives the fatigue ERD |
| EMG | **Separate device**, model open (section 17) | **5**: 2 on the biceps (bipolar), 2 on the triceps (bipolar), 1 reference on bone | Biceps brachii, triceps brachii | ≥ 1000 Hz | 2 channels feed both the EMG decoder and the fatigue features |
| Sync | LSL (Lab Streaming Layer); markers through the g.Nautilus DIGITAL IN or a software marker stream | | | | One clock for EEG, EMG and markers |

- **Gel electrodes (Sponsor, 2026-12-24):** each g.SCARABEO electrode needs conductive gel put into it before the impedance check. If a site is not green, add gel or refit it, then measure again (flow 7.8, page 2). The built-in g.Nautilus impedance check supports g.SCARABEO.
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
   • Operator: virtual arm, live traces, fatigue level, alerts
   • Participant: cue arrows, repetition count, fatigue form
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
   Method:  scipy iirnotch; past samples only (causal), same for training and live;
            zero-phase only for the offline M2 checks
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. BAND-PASS FILTER          │   ← source_code/common/bandpass_filter.py
 └──────────────┬───────────────┘
   • Keeps 4-40 Hz
   Method:  Butterworth order 4 (sos), past samples only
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
   • Decoder: 500 ms window, 125 ms step, cut after the filter bank (7.4)
   • ERD for fatigue: 1 s window, 0.5 s step
                │
                ▼
 ┌──────────────────────────────┐
 │ 7. RESULT                    │
 └──────────────────────────────┘
   • Clean running EEG for the decoder; clean windows for ERD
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
   • Runs on the running signal, before windowing; past samples only
   • First 1.5 s after a start discarded (order 2 needs 0.7 s to settle, A50)
   • Bad electrode: training stops and names it; live gives "no EEG decision"
   Method:  Butterworth order 2 per band (fbcsp_filter_order; order 4 was slower and not better, A50)
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. CSP ONE-VS-REST           │   ← source_code/eeg/fbcsp/csp_spatial_filters.py
 └──────────────┬───────────────┘
   • Per class c and band: solve Sigma_c w = lambda (Sigma_c + Sigma_not_c) w
   • Keep 2 largest + 2 smallest lambda -> 4 filters
   • Refitted inside each split, training trials only
   Method:  scipy.linalg.eigh after removing empty directions (16 average-referenced
            channels hold only 15 independent signals)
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
   • Ranked on one average per trial; refitted inside each split
   Method:  sklearn mutual_info_classif, fixed seed (fbcsp_random_seed)
                │
                ▼
 ┌──────────────────────────────┐
 │ 8. SVM AND PLATT             │   ← source_code/eeg/classifier/eeg_svm_one_vs_rest.py
 └──────────────┬───────────────┘
   • One linear SVM per class -> Platt probability
   • Divide by the sum so the 3 values sum to 1
   • Comparison at M5: LDA on the same features and splits (Sponsor, 2026-12-28)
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
2. CSP solves Σ_c w = λ (Σ_c + Σ_not-c) w, so λ runs from 0 to 1 and 0.5 means no difference (same w as Σ_c w = λ′ Σ_not-c w). The largest λ give filters strong in class c; the smallest give filters weak in c.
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

**Two methods compared (Sponsor, 2026-12-22):** **A, the main method** = the paper's formula (stages 2, 4, 5) without the stage 3 split. **B, comparison only** = the stage 3 split always on: EEG and EMG together decide rest or movement, EMG alone decides flexion or extension. Both run on the same windows and both results are always reported, overall and per fatigue level, whatever the 60% check says. Whether the live system may still switch to B below 60% is open ([SPONSOR_TODO item 7](Documentation/SPONSOR_TODO.md)).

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
   • 2D virtual arm: current action, outline in the fatigue colour
   • Biceps and triceps as a heat map of EMG activity; operator only
   Method:  PySide6
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. OPERATOR DASHBOARD        │   ← source_code/twin/operator_dashboard.py; PySide6 + pyqtgraph
 └──────────────┬───────────────┘
   • Live traces (biceps, triceps, 1 to 3 EEG channels), action, f, level, alpha
   • Fatigue trend with Borg, brain heat map, signal quality, alert list
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. ALERTS                    │   ← source_code/twin/alerts.py
 └──────────────┬───────────────┘
   • Banner at high fatigue; red pop-up at f >= 0.75 or Borg >= 8
   • Signal-quality alert; operator only
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. RESULT                    │
 └──────────────────────────────┘
   • Live twin and dashboard, end-to-end latency < 500 ms
```

#### Tech stack (Sponsor, 2026-12-24)
One Python program with two windows, both in PySide6. Claude Design makes the look from two temporary briefs (patient and operator), deleted once the designs arrive; its pages are the visual reference and are rebuilt in PySide6.

| Layer | Choice | Reason |
|---|---|---|
| Subject window | PySide6, `source_code/twin/subject_screen.py` | Full screen on the participant's monitor; direct control of when a cue is drawn |
| Operator window | PySide6, `source_code/twin/operator_dashboard.py` | Laptop screen; same program, so no server or browser |
| Live traces, fatigue trend, brain heat map | pyqtgraph | Made for fast scrolling signals |
| Virtual arm | PySide6 drawing, `source_code/twin/twin_view.py` | A simple 2D arm needs no extra library |
| Processing | Separate thread from the windows | Drawing must not delay the signals |
| Journey logic | `source_code/twin/session_flow.py`, `source_code/twin/device_calibration.py` (**built 2026-12-24**) | Independent of the design, so the look can change freely |
| Devices, storage | pylsl, g.NEEDaccess SDK, SQLite | As already planned |

- **Fatigue results** go to the operator window only; the subject window never receives them.
- **Versions:** PySide6 6.12.1 for both windows, plus pyqtgraph 0.14.0 when the operator dashboard is built. Tested together on 2026-12-24: every plot type the dashboard needs draws without errors.
- **Cue time:** the marker is written on the LSL clock right after the cue is drawn ([A45](Documentation/ASSUMPTIONS.md#a45)).

#### Features
| Screen | Must have (M9) | Later |
|---|---|---|
| Subject | Video with Skip, practice, countdown, arrow cues, repetition count, Borg form, rest timers, Stop | Session summary at the end |
| Operator | Session details, Connect / Recalibrate, impedance table, three switchable live traces, current page and cue, action on a 2D arm, heat maps of both muscles and the brain, fatigue score, level and trend, Borg ratings, α, banner and red pop-up, End block, Stop | EMG calibration (once the device is chosen); repetitions to high (M6) |

#### Subject screen (Sponsor, 2026-12-24)
The participant gets a separate window from the operator dashboard. Pages run in this order, set by `run_session_steps` in `source_code/twin/session_flow.py`.

| Page | Used by | Shows | Moves on when |
|---|---|---|---|
| 1. Session details | Operator | Blanks: participant code (P01, never a name), session number, trial number | All blanks are valid |
| 2. Device calibration | Operator | Table of the 16 EEG sites: position, kΩ value, green / yellow / red status and what to do, with the sites that are not ready named on top (`source_code/twin/device_calibration_view.py`; limits in `source_code/twin/device_calibration.py`) | No site is red and C3 is green |
| 3. Instruction video | Participant | The task, repetitions per set, "sets of 10 until you are very tired", what the arrows mean, how to use the fatigue form. **Skip** button from session 2 | Video ends or Skip; then 3 practice cues, not used as data |
| 4. Ready | Participant | Short summary of the task | **Spacebar**, then a 3-2-1 countdown |
| 5. Baseline | Participant | "Relax" and a 90 s timer | Timer ends |
| 6. Decoder calibration | Participant | About 40 cues: arrow up, arrow down or "+" (rest), with random rest lengths | All cues done |
| 7. Exercise set | Participant | Arrow cues at the metronome pace; live repetition count directly under the arrow | 10 repetitions done |
| 8. Fatigue form | Participant | Borg CR-10, same wording every time | Borg < 8: a 3 s "+", then the next set starts by itself (page 7). After every 10 sets: a break until the **spacebar**. Borg ≥ 8: page 9 |
| 9. Recovery | Participant | Rest for 1, 2 and 5 min, each followed by 5 repetitions | All done |
| 10. End | Participant | "Thank you, session finished" | — |

**Cue rules**
- **Arrows:** up = flexion, down = extension, "+" = rest. Black on light grey (`#EBEBEB`), centred, still and equal in size, so eye movement does not differ between classes. Words appear only in the video and practice.
- **Timing:** the program draws each cue live and sends a marker at the same moment (flow 7.2, stage 5). Cues are never played from a video file, because the markers are the decoder labels.
- **Hands:** the spacebar and the form use the arm that is not recorded, only between sets. After the form, that hand goes back to rest before the "+" ends.
- **Stop:** Esc on pages 5–9, or the operator, ends the session at any time and keeps the data recorded so far (presumed, SPONSOR_TODO item 12).
- **End block (Sponsor, 2026-12-24; not built yet):** the operator can end the fatigue block at any time from the first set on. The current set stops without a Borg rating and page 9 (recovery) starts, the same path as Borg ≥ 8. For the red pop-up, the participant's request, or pain. To build in `run_session_steps` in `source_code/twin/session_flow.py`.
- **Between sets (Sponsor, 2026-12-24):** about 10 sets per session, back to back, with a break after every 10 sets (allowed range 10–20) and at most 20 sets. The 3 s "+" keeps a clean rest signal at every fatigue level, needed for the per-level accuracy of deliverable 2. The form, ready page, break and countdown are marked `pause_noise`, because the other hand is moving there ([A44](Documentation/ASSUMPTIONS.md#a44)).
- **Presumed timings and counts:** listed in SPONSOR_TODO item 11, set in `config/session.yaml`.
- **Fatigue results stay hidden from the participant:** f, level, repetitions to high, the rest alert and the twin go to the operator only. Seeing them could influence the Borg ratings, which train and test the fatigue branch.

**Page 2, device calibration**
- **EEG (g.Nautilus PRO):** `Connect` finds the device and shows Connected, or an error with a retry (tip: unplug and reconnect the base station USB to reset it). `Recalibrate` measures all sites again after the operator adds gel or refits an electrode. `Continue` saves the final kΩ values with the session.
- **EMG (added when the device is chosen):** its own `Connect` and `Recalibrate`. If the device cannot report impedance, check the signal instead: quiet at rest, clearly larger when the biceps and triceps are tensed.
- **Colour limits:** section 9. They are placeholders until confirmed from the g.tec manual ([A43](Documentation/ASSUMPTIONS.md#a43)).
- **Reading impedance:** `GDS_GNAUTILUS_GetImpedance` in g.tec's g.NEEDaccess SDK (`source_code/acquisition/eeg_impedance.py`). Without the SDK, the operator checks it in g.tec's software and confirms it on this page.
- **During a session:** the operator can return here between sets if an electrode comes loose. Recording pauses, and the baseline is re-recorded or the session flagged (A3).

#### Operator dashboard (Sponsor, 2026-12-24)
Built in two parts (section 13). **M9a:** the view `live` on replayed data, with stand-in results until the decoders exist. **M9b:** the devices, the real decoders and the views `details`, `device_calibration` and `finished`.

| Panel of `live` | Shows | File in source_code/twin/ |
|---|---|---|
| Top bar | Participant code, session, trial; what the participant sees now, with the cue; set, repetition, time since the baseline started, delay (flagged above 500 ms); a tag while results are simulated; **Check electrodes** (between sets), **End block** (first set until recovery), **Stop session** | operator_dashboard.py |
| Signal traces | Biceps and triceps, always; plus 1 to 3 EEG channels, each switchable while running to any of the 16 sites (Sponsor, 2026-12-26); last 10 s. At the start: one EEG channel, C3. The scale adjusts itself and is shown as text | signal_traces_view.py |
| Action and arm | REST, FLEXION or EXTENSION and a 2D arm whose outline has the fatigue colour | twin_view.py |
| Muscle activity | Biceps and triceps of that arm as a heat map, and a sentence naming the more active one | twin_view.py |
| Fatigue | Score, level, repetitions to high, EEG / EMG weight; trend of the whole session with limit lines at 3.3, 6.6 and 7.5; Borg rating of each set below it, never on the same axis | fatigue_view.py |
| Brain activity | The 16 sites as a heat map; a site with a poor signal is crossed out | brain_map_view.py |
| Alerts | Banner, red pop-up (never covers the traces) and a list with times | alerts.py, operator_dashboard.py |

- **Look (accepted by the Sponsor, 2026-12-26):** light, from the Sponsor's Claude Design: page `#eef1f4`, white panels, fixed 1536 × 864 px page shown full screen. In both heat maps, darker means more active. All colours are in `source_code/twin/dashboard_style.py`.
- **Colours:** muscle signals are blue, brain signals pink. Green, amber and red only mean the fatigue level (on the calibration page: impedance).
- **An empty panel says why,** for example "Starts after baseline", "Fatigue score starts in session 2" or "EEG signal lost".
- **States to test:** video, baseline, calibration, session 1, low, moderate, high, pop-up by score, pop-up by Borg, break, recovery, poor signal, signal lost, end-block question, stop question.
- **Never more than is measured:** the arm follows the recognised action, not a measured angle ([A48](Documentation/ASSUMPTIONS.md#a48)); each muscle has one sensor, so it has one even colour.

**How the values are calculated**
- **Score on screen** = 10 × f, cut (not rounded) to one decimal, so 6.58 never shows as "6.6" with level moderate.
- **Muscle activity** = EMG RMS over 0.25 s ÷ the resting level of the same muscle (its median in the 90 s baseline), because raw µV cannot be compared between two muscles ([A49](Documentation/ASSUMPTIONS.md#a49)). One colour scale for both muscles, from rest to the strongest activity so far in either (95th percentile, at least 2 × rest). The sentence uses the average over each movement: "About equal" if they are less than 10 % of the scale apart, "Both near rest" if both are below 10 %.
- **Brain activity** = drop in 8–30 Hz power against the baseline, averaged over the movements of the current set and shown from 10 movements on, on a scale of 0–60 %. Flagged electrodes are left out ([A47](Documentation/ASSUMPTIONS.md#a47)).
- **Alerts:** limits in section 9. The pop-up appears at most once per set; a second reason only goes to the list. The pop-up by score also offers **End block**.

**Architecture: from signal to screen in three threads.** `apps/run_replay.py` opens the window and starts threads 1 and 2. Paths start at `source_code/`.
```
 THREAD 1  SENDER    replay only; in M9b the devices and the subject window send
   replay_session_recording()             acquisition/file_replay.py
        │
        ▼  LSL: EEG 16 channels at 500 Hz, EMG 2 channels at 1000 Hz, markers (cue, set, Borg)

 THREAD 2  WORKER    one step every 125 ms
   RealtimePipeline.step()                twin/realtime_pipeline.py
     1. read new samples                  acquisition/lsl_eeg_stream.py, lsl_emg_stream.py, lsl_markers.py
     2. filter                            eeg/prefilter/eeg_prefilter.py, emg/prefilter/emg_prefilter.py
     3. find bad electrodes               eeg/prefilter/artefact_flags.py
     4. muscle activity ► arm heat map    twin/realtime_pipeline.py
     5. brain activity ► head heat map    eeg/erd/erd_band_power.py
     6. action, fatigue, EEG weight       twin/realtime_pipeline.py, stand_in_decision(); M9b: real decoders
        │
        ▼  one LiveState, sent as a Qt signal; the worker never waits for the screen

 THREAD 3  SCREEN    the only thread that draws
   OperatorDashboard.show_state()         twin/operator_dashboard.py
     ├─ nothing, banner or red pop-up?    twin/alerts.py
     └─ every panel redraws its own part
```
**Inside the window**
```
 OperatorDashboard (the window)           twin/operator_dashboard.py    PySide6
 ├─ Top bar                               twin/operator_dashboard.py    PySide6
 ├─ Traces: 2 muscles, 1 to 3 EEG         twin/signal_traces_view.py    lines pyqtgraph, menus PySide6
 ├─ Arm with biceps / triceps heat map    twin/twin_view.py             PySide6, the SVG from Claude Design
 ├─ Brain heat map                        twin/brain_map_view.py        pyqtgraph
 ├─ Fatigue score and trend line          twin/fatigue_view.py          trend pyqtgraph, score PySide6
 ├─ Banner and alert list                 twin/operator_dashboard.py    PySide6
 └─ Red pop-up, never covers the traces   twin/operator_dashboard.py    PySide6
```
- **Only thread 3 touches the window.** If drawing is slow, the picture is late but no sample is lost: every `LiveState` carries its own samples and waits in line.
- **Testable without a screen:** `realtime_pipeline.py` and `alerts.py` contain no PySide6.
- **One name per value:** `LiveState` uses the `data-field` names of the design. Any value may be `None`; the panel then says why.
- **Time per update (limit 125 ms):** processing about 5 ms (median, without decoders), redrawing about 20 ms with 1 px trace lines. Thicker lines took 70 ms to over 1 s, so the traces stay at 1 px (measured on the project laptop with sample data, 2026-12-24).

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
   • Runs after the session on the saved signals, no time limit (Sponsor, 2026-12-27)
   • Live filters delay EEG about 22 ms, EMG about 2 ms: dt comes out about 20 ms too short;
     correct for it or use zero-delay filters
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
   • Fatigue: train on the other participants (both loads) -> test on the one left out (LOSO)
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
| `filter_order` | — | Butterworth order of the pre-filters | 4 | config | source_code/common/bandpass_filter.py |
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
| `fbcsp_filter_order` | — | Butterworth order of the filter bank | 2 (was 4, A50) | config | source_code/eeg/fbcsp/filter_bank.py |
| `fbcsp_random_seed` | — | Seed for feature ranking | 20261226 | config | source_code/eeg/fbcsp/mutual_info_selection.py |
| `fbcsp_min_trials_per_class` | — | Fewest trials per class before training may start | 10 (no source, A50) | config | source_code/eeg/fbcsp/csp_spatial_filters.py |
| `erd_band_freq_hz` | — | mu/beta band for ERD | [8, 30] Hz | config | source_code/eeg/erd/erd_band_power.py |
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
| `impedance_max_kohm` | — | EEG impedance limit for green | 10 kΩ (placeholder, A43) | config | source_code/twin/device_calibration.py |
| `impedance_moderate_max_kohm` | — | EEG impedance limit for yellow; above it is red | 20 kΩ (placeholder, A43) | config | source_code/twin/device_calibration.py |
| `practice_cue_count` | — | Practice cues after the video, not used as data | 3 | config | source_code/twin/session_flow.py |
| `skip_video_from_session_number`, `start_countdown_duration_s`, `live_*` (7 keys) | — | Subject-screen timings and counts (presumed, SPONSOR_TODO item 11) | see config | config | source_code/twin/session_flow.py |
| `borg_stop_rating` | — | Stop the fatigue block (Borg 7 = high but acceptable; stop at 8) | 8 | config | protocol |
| `max_latency_ms` | — | Live limit for the system delay (filters, vote, computing, wireless, screen); window filling not included | 500 ms | config | source_code/twin/realtime_pipeline.py |

## 9. Conditions, thresholds and decision rules

| Rule | Condition | Action | File |
|---|---|---|---|
| EMG rate check | `emg_sampling_rate_hz` < 1000 | Stop with an error | source_code/acquisition/lsl_emg_stream.py |
| EEG channel check | stream channels ≠ config list | Stop with an error | source_code/acquisition/lsl_eeg_stream.py |
| Impedance (placeholder limits, A43) | green ≤ 10 kΩ; yellow > 10 to 20 kΩ; red > 20 kΩ or no signal | Red: add gel or refit, recording blocked. Yellow: allowed, improve if possible. C3 must be green (only site of the fatigue ERD) | source_code/twin/device_calibration.py |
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
| Rest alert | fatigue level = high | Banner "High fatigue: plan a rest" and the arm in the fatigue colour; operator dashboard only, never on the subject screen | source_code/twin/alerts.py |
| Overexertion alert (Sponsor, 2026-12-24) | f ≥ 0.75 in 3 fatigue windows in a row (1.5 s), or Borg ≥ 8 | Red pop-up until acknowledged, at most once per set; operator dashboard only. 0.75 is provisional: re-check at M6 ([A46](Documentation/ASSUMPTIONS.md#a46), SPONSOR_TODO item 16) | source_code/twin/alerts.py |
| Stop the fatigue block | Borg ≥ 8 (7 is high but acceptable), participant request, or pain | End the block and start recovery: automatic at Borg ≥ 8, otherwise the operator presses **End block** | source_code/twin/session_flow.py |
| Latency | system delay > 500 ms (filters, vote, computing, wireless, screen) | Log and flag the run; always report the full reaction time, window filling included, beside it | source_code/twin/realtime_pipeline.py |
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
| System delay | < 500 ms | | Live requirement; the full reaction time (window filling adds about 250 ms) is always reported beside it |

## 11. Experiment protocol and constants

**Test environments, in order**
1. Simulator through the full pipeline.
2. LSL replay of Biomed_SPC, Kueper, and later own files at real speed.
3. Live lab sessions over LSL.

**Stack:** Python 3.11+, numpy, scipy, mne, own CSP/FBCSP code, scikit-learn, pylsl, SQLite, pytest. Operator dashboard and subject screen: PySide6 + pyqtgraph (Sponsor, 2026-12-24).

**Session protocol**
1. Fit the electrodes and put gel into each EEG electrode; check impedance on the device calibration page (flow 7.8, page 2; limits in section 9). Then the instruction video and 3 practice cues.
2. 90 s of rest as the baseline.
3. Calibration: about 40 cued trials of rest / flexion / extension, with random rest lengths. This trains both decoders and gives the fresh baselines.
4. Fatigue block: sets of 10 repetitions at metronome pace, back to back, Borg CR-10 after each set; about 10 sets, with a break after every 10 (flow 7.8). Borg 7 counts as high but the block continues; stop at Borg ≥ 8, at the participant's request, or on any pain.
5. Recovery block: rest for 1, 2 and 5 min, each followed by a 5-repetition test set.
6. Main fatigue test: train the k-NN on the other participants (both loads) and test on the one left out (Sponsor, 2026-12-27). Half the participants start with no load, half with 1.5 kg. A block also ends at `live_set_max_count` sets (config/session.yaml), so a no-load session ends even without high fatigue. Participants: 10–20 healthy adults, 2 sessions each on the same day, at least 3 hours apart, one with no load and one with 1.5 kg; the time of day may differ between participants (Sponsor, 2026-12-27).

**Always kept constant**
- **Load:** the same within a session (no load or 1.5 kg). **Pace:** a metronome, fixed per set.
- **Posture:** upper arm supported; horizontal-plane movement or resistance both ways, so the triceps works in extension. **Range of motion:** the same in every set.
- **Electrodes:** sites marked on the skin and reused in the second session. **Arm:** the same arm every session.
- **Participant state:** no other arm exercise on the day.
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
  Documentation/References/     evidence registry: sources.jsonl, evidence.jsonl, reviews.jsonl, checklists/; pages made from it: EVIDENCE.md, TO_REVIEW.md; References.xlsx (thesis list, filled later); full_text/ and PDFs stay out of git
  .claude/agents/research-eeg/  six EEG research agents (AGENT_ROLES.md section 8)
  .claude/skills/               research (runs a swarm), evidence-registry (evidence rules, evidence.py)
  .gitignore                    keeps recordings/, raw-data files, .venv/, caches and secrets out of git
  pyproject.toml                pytest settings
  requirements.txt              pinned stack
  config/session.yaml           every tunable number (P3)
  config/simulator.yaml         simulator-only numbers (test data; Sponsor-approved at M1 G1)
  config/simulator_model.npz    simulator signals fitted to public data (statistics only, no raw signals; A27, A28)
  source_code/common/                   config_loader.py, notch_filter.py, bandpass_filter.py, sliding_windows.py, feature_scaling.py
  source_code/acquisition/              lsl_eeg_stream.py, lsl_emg_stream.py, lsl_markers.py, file_replay.py, eeg_impedance.py (M9)
  source_code/datasets/                 session_recording.py, biomed_spc_loader.py, kueper_loader.py
  source_code/datasets/simulator/       simulator_config.py, fatigue_curve.py, simulator_model.py, fit_simulator_model.py, emg_simulator.py, eeg_simulator.py, simulate_session.py
  source_code/eeg/prefilter/            eeg_prefilter.py, common_average_reference.py, artefact_flags.py
  source_code/eeg/fbcsp/                filter_bank.py, csp_spatial_filters.py, log_variance_features.py, mutual_info_selection.py, fbcsp_model.py (joins the steps per class)
  source_code/eeg/erd/                  erd_band_power.py
  source_code/eeg/classifier/           eeg_svm_one_vs_rest.py
  source_code/emg/prefilter/            emg_prefilter.py
  source_code/emg/activity_features/    amplitude_features.py, count_features.py, coactivation_ratio.py
  source_code/emg/fatigue_features/     spectral_features.py, mdf_slope.py, zero_crossing_rate.py
  source_code/emg/classifier/           emg_svm_one_vs_rest.py
  source_code/fatigue/                  baseline_ratio.py, borg_labels.py, knn_fatigue_score.py, fatigue_levels.py, fatigue_prediction.py
  source_code/fusion/                   fusion_weight.py, fused_decision.py, majority_vote.py
  source_code/coupling/                 onset_latency.py
  source_code/evaluation/               time_ordered_split.py, classification_metrics.py, dominance_by_level.py, statistics_tests.py, prefilter_checks.py (M2), eeg_feature_checks.py, eeg_feature_figures.py, fbcsp_parameter_sweep.py (M4)
  source_code/twin/                     realtime_pipeline.py, twin_view.py, operator_dashboard.py, signal_traces_view.py, fatigue_view.py, brain_map_view.py, dashboard_style.py, subject_screen.py, alerts.py, session_flow.py, device_calibration.py
  source_code/report/                   session_database.py, lifetime_report.py, llm_provider.py, number_checker.py
  apps/                         run_offline.py, run_replay.py, run_live.py, preview_subject_screen.py (try the subject window without devices), preview_operator_dashboard.py (the operator screen with sample values)
  tests/                        mirrors source_code/ (one test file per module), plus repo-level tests test_session_yaml.py, test_repository_layout.py, research/ (evidence registry and agents) and end_to_end/ (whole-app tests, M9)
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
| M4 | EEG features | source_code/eeg/fbcsp/, source_code/eeg/erd/ | EEG Engineer (can run ∥ M3), Signal QA Engineer, Evaluation Scientist | CSP separates a simple test signal with a known, strong pattern > 90% (proves the code, not the method; Sponsor, 2026-12-26); ERD sign correct; selected features = 8 | Tests pass |
| M5 | Decoders | source_code/eeg/classifier/, source_code/emg/classifier/ | EEG Engineer ∥ EMG Engineer, Signal QA Engineer, Evaluation Scientist | Probabilities sum to 1; simulator accuracy above chance; flexion vs extension on real people judged against the 60% target of A20 (Biomed_SPC as development check, own session 1 decides); EEG decoder: LDA compared with SVM on the same features and splits (SPONSOR_TODO 25) | Both decoders train and predict through one interface |
| M6 | Fatigue branch | source_code/fatigue/, source_code/common/feature_scaling.py | Fatigue & Fusion Engineer, Signal QA Engineer, Evaluation Scientist | Reproduces the calculation example (f = 0.359, α = 0.415); simulator Spearman(f, true F) > 0.8; levels and countdown correct | Tests pass; no test data in training or scaling |
| M7 | Fusion and decision | source_code/fusion/ | Fatigue & Fusion Engineer, Signal QA Engineer, Evaluation Scientist | Worked example (0.079, 0.692, 0.229); fallback triggers below 0.60; vote correct; methods A and B (7.7) both run on the same windows | Tests pass; A and B accuracy reported side by side |
| M8 | Evaluation and latency | source_code/evaluation/, source_code/coupling/ | Evaluation Scientist (build), Signal QA Engineer, Real-time Test Engineer | Metrics match scikit-learn; permutation on random labels p > 0.05; leakage guard fails on overlap; onset latency recovers a simulated delay | `apps/run_offline.py` writes all result tables |
| M9a | Operator dashboard on replay, with stand-in results (started early, Sponsor 2026-12-24) | source_code/acquisition/ (lsl_eeg_stream.py, lsl_emg_stream.py, lsl_markers.py), source_code/eeg/erd/erd_band_power.py, source_code/twin/ (realtime_pipeline.py, alerts.py, operator_dashboard.py and its panels), apps/run_replay.py | Acquisition Engineer, EEG Engineer, Twin Engineer, Interface Design Reviewer, Signal QA Engineer, Real-time Test Engineer, Evaluation Scientist | Default simulated session gives exactly one banner (08:08) and one pop-up (09:14, set 8), ± 1 s; test bursts name the right muscle; sample to screen: 95th percentile < 500 ms over the full session, no sample lost | The view `live` runs on replay, and the Sponsor accepts the screenshots next to the design |
| M9b | Live pipeline, twin, remaining operator views, subject screen | source_code/twin/, source_code/acquisition/eeg_impedance.py, apps/run_replay.py, apps/run_live.py | Twin Engineer, Interface Design Reviewer, Signal QA Engineer, Real-time Test Engineer, Evaluation Scientist | Replay of a full simulated session with latency < 500 ms, logged; each subject-screen cue has its marker; fatigue results never appear on the subject screen | Twin, dashboard and the 10-page subject screen run on replay |
| M10 | Database and lifetime report | source_code/report/ | Twin Engineer, Signal QA Engineer, Evaluation Scientist | Report regenerates identically from the database; checker rejects an altered number | Report produced from the database |
| S1–S4 | Stretch (after M10) | Training sequence (S1), Remotion video (S2), feedback report (S3), camera rep counting (S4) | as needed | per item | User approves each one |

**Status:** M0 done 2026-12-20 (132 tests pass). M1 done 2026-12-21 (255 tests pass; all 9 requirements met, [M1 report](source_code/datasets/results/01_data/M1_report.md)); reopened 2026-12-22: simulator signals now fitted to real people (revised REQ-M1-03/-04 accepted by the Sponsor). M2 done 2026-12-22 (331 tests pass; 10 of 10 requirements met, accepted by the Sponsor, [M2 report](source_code/evaluation/results/02_prefilter/M2_report.md)). M9 started early 2026-12-24 at the Sponsor's request: the subject journey, the impedance colour logic and the subject window (plain look, design to follow) are built; the operator dashboard (M9a) has its content fixed in 7.8 and goes to Claude Design next, no code yet. M4 done 2026-12-28: 9 of 9 requirements met on development checks ([results](source_code/evaluation/results/04_eeg_features/)), filter order 2 and the EEG-Q01 answer accepted by the Sponsor ([M4 plan](Documentation/M4_plan.md)). Flexion vs extension from EEG alone stays near chance (about 51 %). M3, M5–M10 and S1–S4 open.

## 14. Validation check per stage

| Flow stage | Check (unit test on a known signal + simulator run) |
|---|---|
| 7.2 Acquisition | Replayed markers line up with samples within 1 sample; rate and channel checks fire |
| 7.3 EEG pre-filter | 50 Hz removed (≥ 30 dB); 10 Hz sine kept (within 1 dB); CAR gives zero mean across channels; flags on synthetic artefacts |
| 7.4 EEG decoder | CSP eigenvalues sorted and filters normalised; a simple test signal with a known, strong pattern separated > 90%; probabilities sum to 1 |
| 7.5 EMG decoder | Feature formulas match hand values; probabilities sum to 1; rule-based baseline correct on synthetic signals |
| 7.6 Fatigue branch | Calculation example reproduced exactly; f rises with simulated F; Borg mapping correct |
| 7.7 Fusion | Worked example reproduced; α in [0.2, 0.8]; fallback path tested |
| 7.8 Twin | End-to-end latency < 500 ms on replay; one marker per cue shown; impedance colours correct at the limits; Borg 8 leads to recovery |
| 7.9 Report | Database round-trip; number checker blocks mismatches |
| 7.10 Evaluation | No overlap between train and test; metrics equal scikit-learn |

## 15. Assumptions
All assumptions (A1–A25), each with a link to the file or folder that depends on it, how it is validated and what happens if it fails, are in **[Documentation/ASSUMPTIONS.md](Documentation/ASSUMPTIONS.md)**. A new assumption is logged there before its code is merged (P5).

## 16. Limitations
1. No public dataset has fatigue labels. Until own data exists, the fatigue branch, α fusion and deliverables 2–5 are checked on the simulator only.
2. Neither public dataset matches the full setup: Biomed_SPC has no triceps, and Kueper movements are driven by an orthosis.
3. Small sample (10–20 people, 2 sessions): statistics are preliminary.
4. Healthy adults only.
5. Borg is subjective, and the band-to-label mapping is this project's own choice.
6. The base paper is weak: n = 5; a 200 Hz armband with a 150 Hz filter edge it cannot capture; inconsistent accuracy figures; α coefficients fitted to its own data.
7. α is set by formula, so dominance is built in; deliverable 2 uses the separate per-level test.
8. EEG flexion vs extension may be near chance; at high fatigue α = 0.8 could lower fused accuracy (fallback rule).
9. The 500 ms EEG window adds about 250 ms of lag. This is outside the 500 ms system limit, so the full reaction time is always reported beside it.
10. k-NN needs one labelled session per person (cold start), and accuracy may drift between sessions. The two sessions differ in load and time of day, and fatigue may carry over from the first to the second.
11. The ERD–fatigue link is the project's hypothesis; no confirmed source yet.
12. Spectral features also depend on joint angle, so windows must be phase-locked.
13. Hardware models are open and ethics approval may be late.
14. The twin monitors and gives feedback only; it gives no physical assistance.

## 17. Open decisions
Stop and ask the user before deciding any of these.

| Decision | Default allowed in tests and simulation only |
|---|---|
| EMG device model (must reach ≥ 1000 Hz, LSL output) | Simulated EMG at 1000 Hz |
| Confirm g.Nautilus PRO specs (500 Hz, LSL app) against the manual; model and DIGITAL IN confirmed from the label | 500 Hz |
| EEG impedance colour limits from the g.tec manual or software (A43) | Green ≤ 10 kΩ, yellow ≤ 20 kΩ, red above |
| Access to the g.NEEDaccess SDK, to read impedance in our program | Simulated impedance values |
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
