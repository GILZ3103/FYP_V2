# Design brief: EEG–EMG elbow study, subject screen

## What to design
One screen, `subject.html`, drawn as an HTML mock-up for a university lab study. A healthy adult bends and straightens one elbow while brain (EEG) and muscle (EMG) signals are recorded. This screen tells them what to do, one thing at a time.

- **Seen by:** the participant, seated about 1 m away, with sensors on one arm. They use the spacebar and mouse with the other hand.
- **Display:** full screen, 1920 × 1080.
- **Tone:** simple and scientific. Short labels and large text; no greetings, explanations or friendly phrases. Use the exact text in quotes below and add none.
- **Setup is not on this screen.** The researcher enters the session details and checks the sensors on a separate screen, while this one shows only "Calibration".

## Rules that must not change
These protect the recorded signals.
1. **Cue pages:** background `#EBEBEB`, black cue, nothing else that moves. No animation, fade, flash or colour change.
2. **Three cues, same centre and same visual size:** arrow up = bend (flexion), arrow down = straighten (extension), "+" = rest. No words next to them.
3. **The background stays the same on every subject page**, so the brightness never jumps.
4. **The repetition count sits directly under the cue**, for example "4 / 10". It keeps the same place and size.
5. **The subject page never shows** a fatigue score, fatigue level, prediction, warning about fatigue, or raw signals.

## Views, in order
Show one view at a time. `exercise_set`, `fatigue_form` and `rest` repeat for every set; `break` comes after every 10 sets. In recovery, each `recovery_rest` is followed by an `exercise_set` of 5 repetitions, with no form.

| View id | Content | Leaves when |
|---|---|---|
| `device_calibration` | "Calibration" | Operator continues |
| `video` | 16:9 video area (placeholder), **Skip** button that can be hidden | Video ends or Skip |
| `practice` | Label "Practice", then a cue. The words "Bend", "Straighten", "Rest" are allowed only here | Automatic |
| `ready` | "Ready", the name of the next part ("Baseline" or "Exercise"), "Press spacebar to start" | Spacebar |
| `countdown` | Large 3, 2, 1 | Automatic |
| `baseline` | "+" in the centre, "Baseline: stay still", time left | 90 s |
| `decoder_calibration` | Cue only | Automatic, about 4 min |
| `exercise_set` | Cue and repetition count | Automatic, 10 repetitions (5 in recovery) |
| `fatigue_form` | Question and 11 large buttons, 0–10 (below) | A rating is confirmed |
| `rest` | "+" only | Automatic, 3 s |
| `break` | "Break", "Sets completed: 10", "Press spacebar to continue" | Spacebar |
| `recovery_rest` | "+", "Recovery", time left | 1, 2 or 5 min |
| `end` | "Session complete" | — |
| `stopped` | "Session stopped" | — |

A small "Esc = stop" stays in the bottom-left corner from `baseline` to `recovery_rest`.

## Fatigue form
- Question: "How tired does your arm feel right now?"
- Buttons 0 to 10 in one row, at least 90 px wide. The participant clicks with the other hand.
- Labels: 0 Nothing at all, 1 Very weak, 2 Weak, 3 Moderate, 5 Strong, 7 Very strong, 10 Extremely strong. The other numbers have no label.
- All buttons have the same colour, with no green-to-red scale, because colour would influence the answer.
- Choosing a number selects it, and **Confirm** sends it. No number is selected at the start.

## Technical requirements
The final screens are built in **PySide6 (Qt for Python)**. This design is the visual reference, so it must be easy to rebuild there.
- One HTML file that opens without internet. No online fonts or resources; use Segoe UI.
- Use flat colours, simple borders and simple rectangles, circles and rows. No blur, shadows, gradients, transparency or animation.
- Each view is one `<section>` whose `id` is the view name in this brief. Name each changing value with `data-field`, for example `data-field="repetition_number"` or `data-field="time_left_s"`, so it maps to one Qt widget.
- Cues are SVG with the ids `cue_flexion`, `cue_extension` and `cue_rest`; they are reused directly in Qt.
- Use made-up sample data, and add a small switcher to preview every view and state.
- End with a style table: every colour (hex), font size, spacing and button size in px.
- Everything works by keyboard with a visible focus outline; text contrast is at least 4.5 : 1.

## Not needed
Login, settings, phone layout, dark mode, sound, and the researcher's screen.
