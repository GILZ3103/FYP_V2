# Handoff: operator screen (M9a), stage 2

Temporary. Delete this folder and `Documentation/M9_design_brief_operator.md` once stage 2 is accepted, after telling the Sponsor.

## Status, 2026-12-26
- **Stage 1 is done and the Sponsor accepted the look.** The screen shows all 15 states with sample values; 513 tests passed. Committed after a label check.
- **Stage 2 (live replayed data) is paused** (Sponsor, 2026-12-26): M3 and M4 come first. Then stage 2 can use the band power module of M4. Do not redesign the screen.
- Way of working (Sponsor): one Sonnet agent writes the code; the main Opus session writes the task brief, reviews the code and checks the pictures.

## Read
| What | Where |
|---|---|
| Content, calculations, three-thread architecture, alerts | `MASTERPLAN.md` sections 7.8, 9, 13 |
| Approved plan: file list, requirements M9a-01 to M9a-10, pass marks | `C:\Users\HUAWEI\.claude\plans\i-think-i-will-zesty-oasis-of-a2ba92a7-8a3d-47ca-965f-cb0327adab8c.md`. Out of date in it: the look, the package versions, "three switchable traces" |
| What the screen expects | `LiveState` and `empty_panel_reason()` in `source_code/twin/realtime_pipeline.py` |
| The window | `source_code/twin/operator_dashboard.py`: `show_state()`, `show_overexertion()`, signals `end_block_requested`, `stop_requested`, `check_electrodes_requested` |
| Sample states and screenshots | `apps/preview_operator_dashboard.py`; pictures in `built/` |
| Agent rules | `Documentation/AGENT_ROLES.md` sections 5 and 6, role 7.8: copy sections 6 and 7.8 unchanged into the agent prompt |

## Stage 2: build
Stream readers, filter split, band power, `RealtimePipeline`, `alerts.py`, `apps/run_replay.py`, two config keys: as in the plan. Also:
- **End block** needs a new path in `run_session_steps` (`source_code/twin/session_flow.py`): the current set stops and recovery starts. The patient session owns that file: tell the Sponsor first.
- `OVEREXERTION_SCORE` in `source_code/twin/fatigue_view.py` moves to the new config key.
- `_page_text()` in `operator_dashboard.py` returns an empty text for practice, ready, countdown, fatigue_form and rest: add them (texts below).
- `empty_panel_reason()` does not know the pages practice, ready and countdown before the baseline: a panel there would be empty without a reason.
- After "EEG signal lost" the EEG buffers restart at the left edge, so their sweep no longer lines up with the muscle traces: keep the write positions together.
- Before sending brain map screenshots, find out why the strongest site on the simulator was CP1 and not C3.

## Waiting for the Sponsor
| Question | PM recommendation |
|---|---|
| Hide "Set 8, 10 / 10" once recovery has started (Borg pop-up state)? | Yes |
| Top bar texts for the pages without one | "Practice", "Ready", "Countdown", "Borg rating", "Rest +" |
| Borg rating after **End block**, before recovery? | Yes. Until decided: straight to recovery, as in MASTERPLAN |

## Measured facts
- **Trace pens must be exactly 1 px wide,** not smoothed. Thicker or smoothed lines: 75 to 1300 ms per redraw.
- **Redraw time is not settled.** Full redraw 45 ms (95 % under 53 ms) at 125 % scaling with 3 traces; later repeats 54 to 138 ms with peaks up to 500 ms while Windows was compressing memory. Measure again with other programs closed. Limit: 125 ms.
- Score on screen = 10 x f, cut to one decimal (`score_text()` in `source_code/twin/fatigue_view.py`).
- Default simulated session: banner at 08:08; pop-up at 09:14 in set 8; Borg 8 at 09:19; highest score 7.67.
- On replay the triceps almost never wins, even in extension (SPONSOR_TODO item 6). This is not a screen bug.
- The full-screen window has not been opened by an agent, only drawn off screen.

## Rules that are easy to miss
- Stop and ask the Sponsor before changing AGENT_ROLES.md, deviating from MASTERPLAN.md, or committing or pushing.
- Other chats edit the same files. Read a file again right before editing it, and take the next free ID. The patient session owns `subject_screen.py`, `session_flow.py`, `device_calibration.py` and `device_calibration_view.py`.
- A GateGuard hook blocks the first Bash command and may block new files once: state the facts it asks for, then retry. Tell the agent too.
- Run the test suite in parts at the same time: `tests/datasets`, `tests/evaluation`, and the rest.
