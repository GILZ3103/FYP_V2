# Design brief: EEG–EMG elbow study, operator screen

## What to design
One screen, `operator.html`, drawn as an HTML mock-up for a university lab study. A healthy adult bends and straightens one elbow, set after set, until the arm is very tired. Brain signals (EEG, 16 electrodes on the head) and muscle signals (EMG, one sensor each on the biceps and the triceps) are recorded. A program recognises the movement and estimates how tired the arm is. The researcher uses this screen to set up the devices, monitor the session and decide when to stop.

- **Seen by:** the researcher, on a laptop, while also watching the participant. One glance at `live` must answer three questions: What is the arm doing? How tired is it? Is it time to stop?
- **Display:** full screen, 1536 × 864 px.
- **Tone:** simple and scientific. Short labels. Use the exact text in quotes below and add none.
- **Look:** dark background `#191919`, so that signals and active muscles light up.
- The participant has a separate screen and never sees this one.

## Rules that must not change
1. **Muscle signals are blue, brain signals are pink,** in the traces and in the heat maps.

   | | At rest (dark) | Lines, middle | Most active (light) |
   |---|---|---|---|
   | Muscle (EMG) | `#154d97` | `#338ced` | `#cce3fd` |
   | Brain (EEG) | `#7a3560` | `#d67cb0` | `#fbe1ef` |

2. **Heat maps: brighter means more active.** Blend the three colours of the row above and show a small colour bar. No rainbow.
3. **Green, amber and red have one meaning per view:** fatigue level in `live`, electrode quality in `device_calibration`. They always come with a word or a number. Green `#0aac23`, amber `#fbb315`, red `#dc3c3d`; behind white text use the darker red `#b3261e`. Every other button and message stays neutral, including **End block** and **Stop session**.
4. **Only the traces, the arm and the pop-up move.** Nothing blinks.
5. **Show only what is measured.** One even colour per muscle, because each muscle has one sensor.
6. **Fatigue score and Borg rating are different things.** The score (0.0 to 10.0) is calculated by the program. The Borg rating (0 to 10) is the participant's own answer after each set. Never draw both on one axis.
7. **Footer in every view:** "Decision support, not diagnosis". Say "participant", never "patient", and never show a name.

## Views, in order
| View id | Title and content | `data-field` | Leaves when |
|---|---|---|---|
| `details` | "Session details". Fields "Participant code" (hint "Never enter a name"), "Session number", "Trial number". States: empty; valid; error under the field, "Use the format P01" or "Whole number from 1" | `participant_code`, `session_number`, `trial_number` | **Continue**, disabled until all three are valid |
| `device_calibration` | "Electrode check", details below | below | **Continue**, disabled while a site blocks |
| `live` | Dashboard, details below | below | The session ends or is stopped |
| `finished` | "Session complete", or "Session stopped" after a stop. "Sets completed: 8", "Last Borg rating: 8", "Duration: 17:58", "Data saved in: recordings/P01" | `sets_completed`, `last_borg_rating`, `session_time_s`, `data_folder` | **New session** |

## View `device_calibration`
- **EEG panel, "g.Nautilus PRO":** status "Not connected", "Connecting", "Connected" or "Connection failed" (`eeg_status`), with the buttons **Connect** and **Recalibrate**. The failed state adds "Unplug the base station USB and plug it in again".
- **Electrode table,** 16 rows, all visible without scrolling, about a third of the screen wide so that the EMG panel fits beside it. Columns "Electrode", "Position", "kΩ", "Status", "What to do". Row order: FC3, FC1, FC2, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP1, CPz, CP2, CP4. The kΩ value is `impedance_C3` and so on, one per site.
  - Position: FC = "Front", C = "Centre", CP = "Back"; odd number = "left", even = "right", z = "middle". Example: CP4 is "Back, right".

  | Measured | Status, with a coloured dot | What to do |
  |---|---|---|
  | up to 10 kΩ | green "Good" | empty |
  | above 10 to 20 kΩ | amber "Moderate" | "Allowed"; for C3 "Add gel (required)" |
  | above 20 kΩ | red "Poor" | "Add gel or refit" |
  | "—" | red "No signal" | "Add gel or refit" |
- **Which sites block:** every red site, and C3 also when it is amber. Their rows have a slightly different background. Above the table: "Not ready (2): C3, CP4", or "All electrodes ready" (`blocking_sites`).
- **Sample values:** C3 14.0, C4 17.0, CP4 "—", all other sites 4.0 to 9.0.
- **Manual check,** a second version of the EEG panel without values: "Check impedance in the g.tec software" and a checkbox "All electrodes checked" (`manual_check_done`), which enables **Continue**.
- **EMG panel, "Biceps and triceps":** the same two buttons, disabled, with "Device not chosen yet".

## View `live`
A starting point for the layout. Improve it freely, but keep the arm, the fatigue score and the three traces the largest.
```
┌───────────────────────────────────────────────────────────────────────────┐
│ P01 · S2 · T1  Exercise set ↑  Set 6, 6 / 10   08:09  [End block] [Stop]  │
├───────────────────────────────────────────┬───────────────────────────────┤
│ [Biceps ▾]    ▁▂▅▇▅▂▁▁▂▆▇▅▂▁ ┊            │            FLEXION            │
├───────────────────────────────────────────┤  biceps   ████████   4.5 ×    │
│ [Triceps ▾]   ▁▁▂▂▁▁▁▁▂▂▁▁▁▁ ┊            │  ────────────────◯──────────  │
├───────────────────────────────────────────┤  triceps  ░░░░░░░░   1.4 ×    │
│ [EEG C3 ▾]    ∿∿∿∿∿∿∿∿∿∿∿∿∿∿ ┊            │  Biceps more active   ░▒▓█    │
├─────────────────────┬─────────────────────┴───────────────────────────────┤
│ Brain activity      │ FATIGUE  6.6 / 10  HIGH     Brain 60 %, muscle 40 % │
│   ▒▒▓▓██▓▓▒▒        │ trend  __/‾\_/‾\_/‾\_/‾    limits 3.3   6.6   7.5   │
│ average of this set │ Borg     2    4    5    6    6                      │
├─────────────────────┴─────────────────────────────────────────────────────┤
│ 08:08 High fatigue: plan a rest           Decision support, not diagnosis │
└───────────────────────────────────────────────────────────────────────────┘
```
Panel titles on screen: "Action", "Muscle activity", "Fatigue", "Borg rating", "Brain activity", "Alerts". The sample values in this table belong to the state `live_high`.

| Panel | Content, with sample values | `data-field` |
|---|---|---|
| **Top bar** | "P01", "Session 2", "Trial 1". What the participant sees now, with the cue: "Exercise set ↑" (↑ flexion, ↓ extension, + rest). Steps with a timer also show the time left. "Set 6", "6 / 10". Time "08:09". "Delay 84 ms"; above 500 ms a warning icon and "Slow". Tag "SIMULATED RESULTS", can be hidden. Buttons **Check electrodes** (opens `device_calibration`, enabled only between sets), **End block** (enabled from the first set until recovery starts) and **Stop session** (large) | `participant_code`, `session_number`, `trial_number`, `page`, `cue_label`, `time_left_s`, `set_number`, `repetition_number`, `session_time_s`, `latency_ms`, `is_stand_in` |
| **Signal traces** (Sponsor, 2026-12-26; replaces "always exactly three") | "Biceps" and "Triceps", always shown, plus 1 to 3 EEG channels one above the other. Each EEG channel has a menu with the 16 sites; at the start only EEG C3. Buttons **Add EEG** and **Remove**. Each trace shows the last 10 s like a heart monitor: the new signal overwrites the old one behind a small gap. The scale adjusts itself and is shown as text, for example "±150 µV"; no scale buttons | `trace_1_signal`, `trace_1_scale_uv`; the same for the others |
| **Action and arm** | "REST", "FLEXION" or "EXTENSION" in very large letters. Below it a simple 2D arm from the side: the forearm bends for FLEXION, straightens for EXTENSION and stays where it is for REST. The arm outline has the fatigue colour, or grey while there is no level. Caption "Recognised action, not a measured angle" | `action_label` |
| **Muscle activity**, a heat map | Biceps and triceps are two shapes on the upper arm, filled with the blue heat map colour. Both share one scale, so the brighter muscle is the more active one. Beside them "Biceps 4.5 ×" and "Triceps 1.4 ×" (times resting level). Below, one of "Biceps more active", "Triceps more active", "About equal", "Both near rest". Colour bar from "Rest" to "Strongest so far" | `biceps_activity`, `triceps_activity`, `more_active_muscle` |
| **Fatigue** | "6.6 / 10" in very large digits. Level badge "LOW", "MODERATE" or "HIGH". "Repetitions to HIGH: 11", or "—" when unknown or already HIGH | `fatigue_score`, `fatigue_level`, `repetitions_to_high` |
| **Fatigue trend** | The score over the whole session: 0 to 10, up to 30 min, thin limit lines at 3.3, 6.6 and 7.5. Below it the Borg rating of each set, room for 20 sets | `fatigue_trend`, `borg_ratings` |
| **Decision weight** | "Brain 60 %, muscle 40 %": the share of each signal in the decision, or "—" while there is no fatigue score. Small | `fusion_weight_alpha` |
| **Brain activity**, a heat map | A head seen from above, nose at the top, left side on the left, with the 16 sites as small named circles. Columns from left to right: 5, 3, 1, z, 2, 4, 6. Front row FC3, FC1, FC2, FC4; middle row C5, C3, C1, Cz, C2, C4, C6; back row CP3, CP1, CPz, CP2, CP4. One smooth pink area between the sites and nothing outside them. "Average of this set, 10 movements"; before 10 movements "Building, 4 / 10". Colour bar "8–30 Hz power drop vs rest", 0 % to 60 %. A site with a poor signal is crossed out | `brain_map`, `brain_map_movement_count` |
| **Alerts** | The newest alert in one line, the earlier ones in a short list with times: "08:08 High fatigue: plan a rest", "07:40 Poor signal: C4". The other texts: "Overexertion: fatigue score 7.5", "Overexertion: Borg 8", "EEG signal lost" | `alerts` |

On top of `live`:
- **Banner** while the level is HIGH: "High fatigue: plan a rest".
- **Red pop-up:** fill `#b3261e`, white text, button **Acknowledge**. It stays until acknowledged and never covers the three traces. Title "Overexertion", then one of two texts: "Fatigue score 7.5 / 10. Stop the set and rest.", with a second button **End block**, or "Borg 8. The fatigue block ends, recovery starts.", with **Acknowledge** only
- **End block** ends the current set and goes straight to recovery. It asks first: "End block? Recovery starts now.", with **End block** and **Cancel**.
- **Stop session** ends everything, without recovery. It asks first: "Stop session? Recorded data is kept.", with **Stop session** and **Cancel**.

## States of `live`
| State id | What is different |
|---|---|
| `live_intro` | Top bar "Video". Traces run. Both heat maps: "Starts after baseline". Action and fatigue: "Starts after calibration" |
| `live_baseline` | Top bar "Measuring resting level +, 0:42 left". Panels as in `live_intro` |
| `live_calibration` | Top bar "Learning movements ↑, 14 / 40". Muscle heat map runs, brain heat map "Building, 8 / 10". Action and fatigue: "Starts after calibration" |
| `live_session_1` | Top bar "Session 1". Fatigue score and trend: "Fatigue score starts in session 2", so no level, no banner and a grey arm outline. Borg ratings are still shown |
| `live_low`, `live_moderate`, `live_high` | Exercise sets, sample values below. `live_high` shows the banner |
| `live_popup_score` | The red pop-up with the first text |
| `live_popup_borg` | The red pop-up with the second text. Top bar "Recovery 1 / 3 +, 0:59 left" |
| `live_break` | Top bar "Break". Arm still, heat maps keep the last set, **Check electrodes** enabled |
| `live_recovery` | Top bar "Recovery 2 / 3 +, 1:20 left". The trend falls |
| `live_poor_signal` | The third trace is EEG C4, with an icon and "Poor signal". C4 is crossed out in the brain heat map |
| `live_signal_lost` | "EEG signal lost" in the EEG trace, action, fatigue and brain activity, which are empty and grey. No banner. The two muscle traces and the muscle heat map go on |
| `live_end_block_confirm` | The **End block** question |
| `live_stop_confirm` | The **Stop session** question |

Sample values that fit together. The cue in the top bar matches the action.

| State | Time | Set | Repetition | Action | Score, level | Repetitions to HIGH | Brain / muscle | Movements in brain map | Borg ratings so far |
|---|---|---|---|---|---|---|---|---|---|
| `live_low` | 05:33 | 1 | 3 / 10 | FLEXION | 0.5 LOW | 25 | 23 / 77 % | 4, building | none |
| `live_moderate` | 07:10 | 4 | 6 / 10 | EXTENSION | 5.4 MODERATE | 11 | 53 / 47 % | 11 | 2 4 5 |
| `live_high` | 08:09 | 6 | 6 / 10 | FLEXION | 6.6 HIGH | — | 60 / 40 % | 10 | 2 4 5 6 6 |
| `live_popup_score` | 09:14 | 8 | 8 / 10 | EXTENSION | 7.5 HIGH | — | 65 / 35 % | 15 | 2 4 5 6 6 7 7 |
| `live_popup_borg` | 09:19 | 8 | 10 / 10 | REST | 7.6 HIGH | — | 66 / 34 % | 20 | 2 4 5 6 6 7 7 8 |
| `live_recovery` | 11:08 | — | — | REST | 4.8 MODERATE | — | 49 / 51 % | 10 | 2 4 5 6 6 7 7 8 |
| `live_break` (another session) | 10:18 | 10 | 10 / 10 | REST | 6.3 MODERATE | 4 | 58 / 42 % | 20 | 1 2 4 4 5 5 6 6 6 6 |

- **Other states:** `live_intro`, `live_baseline` and `live_calibration` are at 00:00, 00:48 and 02:50. The rest use the values of `live_high`.
- **Muscles:** FLEXION = biceps 4.5 ×, triceps 1.4 ×. EXTENSION = biceps 1.3 ×, triceps 3.8 ×. REST = both 1.0 ×.
- **Trend:** set 1 starts at 05:28, then one set every 30 s, each 20 s long. Score at the start and end of each set, with a small drop between sets:
  - Sets 1 to 8: 0.0–2.2, 2.0–3.8, 3.6–5.0, 4.7–5.9, 5.6–6.5, 6.2–7.0, 6.6–7.4, 7.0–7.6. In `live_recovery` it then falls to 5.4 (10:18), rises to 6.0 in a short test set (10:28) and falls to 4.8.
  - `live_break`, sets 1 to 10: 0.0–1.3, 1.2–2.4, 2.2–3.3, 3.1–4.0, 3.8–4.6, 4.4–5.1, 4.8–5.5, 5.2–5.8, 5.5–6.1, 5.8–6.3.
- **Trace shapes:** muscles are noisy bursts of about 1 s, up to ±100 µV and nearly flat in between. Brain signals are small irregular waves of about ±10 µV.
- **Brain heat map:** strongest around C3, weaker towards the other sites.

## Technical requirements
The final screen is built in **PySide6 (Qt for Python)**, with pyqtgraph for the plots. This design is the visual reference, so it must be easy to rebuild there.
- One HTML file that opens without internet. No online fonts or resources; use Segoe UI.
- Flat colours, simple borders and simple rectangles, circles and rows. No blur, shadows, transparency or animation; the program adds the movement. Blended colours only in the two heat maps and their colour bars.
- Draw the three traces with 1 px lines. Thicker lines take too long to redraw live.
- Each view is one `<section>` whose `id` is the view name in this brief. States change the content of `live`, not its layout. Name each changing value with the `data-field` above.
- The arm is one SVG with the ids `upper_arm`, `forearm`, `elbow` (the turning point), `biceps` and `triceps`, each one closed shape with a flat fill. The head is one SVG with one circle per site, for example `site_C3`. Both are reused directly in Qt, so write their colours and positions as SVG attributes, not in CSS.
- Add a small switcher to preview every view and state. Keep it outside the 1536 × 864 screen area.
- End with a style table: every colour (hex), font size, spacing and button size in px.
- Everything works by keyboard with a visible focus outline; text contrast is at least 4.5 : 1.

## Not needed
Login, settings, phone layout, light version, sound, 3D arm, bars with the probability of each action, all 18 traces at once, a head map in `device_calibration`, a separate signal-quality map in `live`, and the participant's screen.

## Check before you finish
- Every view and state above is in the switcher.
- Every `data-field` above is present, and none is invented.
- Nothing is cut off at 1536 × 864, and the pop-up leaves the three traces visible.
- Words and numbers match the sample values.
