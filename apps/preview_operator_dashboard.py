"""Show the operator screen with the design brief's sample values (no signals, no calculations).

python -m apps.preview_operator_dashboard live_high
    open a state full screen; Left / Right go through all 15, Q closes
python -m apps.preview_operator_dashboard --screenshots FOLDER    save all 15 and 2 extra (more EEG rows) as PNG
"""

import argparse
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication

from source_code.common.config_loader import load_session_config
from source_code.twin.brain_map_view import site_position
from source_code.twin.operator_dashboard import OperatorDashboard
from source_code.twin.realtime_pipeline import LiveState

STATE_IDS = ("live_intro", "live_baseline", "live_calibration", "live_session_1", "live_low", "live_moderate",
             "live_high", "live_popup_score", "live_popup_borg", "live_break", "live_recovery", "live_poor_signal",
             "live_signal_lost", "live_end_block_confirm", "live_stop_confirm")
EEG_NAMES = ("FC3", "FC1", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4")
RATE_HZ = {"EEG": 500, "EMG": 1000}
SWEEP_POSITION_S = 436 / 640 * 10  # where the write position is in the design's pictures
SETS = ((0, 2.2), (2, 3.8), (3.6, 5), (4.7, 5.9), (5.6, 6.5), (6.2, 7), (6.6, 7.4), (7, 7.6))
BREAK_SETS = ((0, 1.3), (1.2, 2.4), (2.2, 3.3), (3.1, 4.0), (3.8, 4.6), (4.4, 5.1), (4.8, 5.5), (5.2, 5.8),
              (5.5, 6.1), (5.8, 6.3))
MUSCLES = {"flexion": (4.5, 1.4, "biceps"), "extension": (1.3, 3.8, "triceps"), "rest": (1.0, 1.0, "rest")}
ALERT_POOR = (460.0, "Poor signal: C4")
ALERT_HIGH = (488.0, "High fatigue: plan a rest")
ALERT_SCORE = (554.0, "Overexertion: fatigue score 7.5")
ALERT_BORG = (559.0, "Overexertion: Borg 8")


def design_wave(signal_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Sample signal: port of wave() in the design's operator.html.

    Inputs: signal_name (as in the trace menu, e.g. "Biceps", "EEG C3").
    Output: (x positions 0-640 = 10 s, values in µV).
    Assumptions: none (sample values, not data).
    """
    seed = 7 + len(signal_name) * 31 + ord(signal_name[-1]) * 13
    is_muscle = signal_name in ("Biceps", "Triceps")
    x_positions = np.arange(0, 641, 1 if is_muscle else 2)
    values_uv = []
    for x_position in x_positions.tolist():
        seed = seed * 16807 % 2147483647
        noise = seed / 2147483647
        if is_muscle:
            is_biceps = signal_name == "Biceps"
            centres_s = (0.9, 2.9, 4.9, 6.75, 8.4) if is_biceps else (1.9, 3.9, 5.9, 7.5, 9.4)
            envelope = 3 + sum((95 if is_biceps else 42) * math.exp(-(((x_position / 64 - centre_s) / 0.42) ** 4))
                               for centre_s in centres_s)
            values_uv.append(envelope * (0.3 + 0.7 * noise) * (-1 if x_position % 2 else 1))
        else:
            phase = ord(signal_name[0]) + ord(signal_name[-1])
            values_uv.append(3 * math.sin(x_position / 2.9 + phase) + 3.5 * math.sin(x_position / 5.3 + phase * 2)
                             + 3 * math.sin(x_position / 11 + phase) + 4 * (noise - 0.5))
    return x_positions, np.array(values_uv)


def sample_signals() -> dict[str, np.ndarray]:
    """One full 10 s pass plus 6.8 s of every signal, so the sweep stands where the design has it."""
    signals = {}
    for name in ("Biceps", "Triceps", *(f"EEG {site}" for site in EEG_NAMES)):
        rate_hz = RATE_HZ["EEG" if name.startswith("EEG") else "EMG"]
        x_positions, values_uv = design_wave(name)
        window_uv = np.interp(np.arange(10 * rate_hz) * 64 / rate_hz, x_positions, values_uv)
        signals[name] = np.concatenate([window_uv, window_uv[:int(SWEEP_POSITION_S * rate_hz)]])
    return signals


def trend_until(session_time_s: float, fatigue_score: float,
                sets: tuple[tuple[float, float], ...] = SETS) -> tuple[tuple[float, float], ...]:
    """Trend of the sample sets (one every 30 s from 05:28, each 20 s long) up to a time.

    Inputs: session_time_s (s); fatigue_score (f, 0-1, the last point); sets ((score at start, at end) on 0-10).
    Output: ((session_time_s, f), ...).
    Assumptions: none (sample values, not data).
    """
    points = []
    for set_index, (start_score, end_score) in enumerate(sets):
        start_s = 328 + set_index * 30
        if start_s <= session_time_s:
            length_s = min(20, session_time_s - start_s)
            points.append((start_s, start_score / 10))
            points.append((start_s + length_s, (start_score + (end_score - start_score) * length_s / 20) / 10))
    points[-1] = (points[-1][0], fatigue_score)
    return tuple(points)


def exercise_state(session_time_s: float, set_number: int, repetition_number: int, action_label: str,
                   fatigue_score: float, level: str, repetitions_to_high: int | None, alpha: float,
                   movement_count: int, borg_ratings: tuple[int, ...], **changes) -> LiveState:
    """One row of the brief's table of sample values.

    Inputs: session_time_s (s); set_number; repetition_number; action_label; fatigue_score (f, 0-1); level;
        repetitions_to_high (None = unknown); alpha (EEG share, 0-1); movement_count (in the brain map);
        borg_ratings (0-10 each); changes (LiveState fields that differ).
    Output: LiveState.
    Assumptions: none (sample values, not data).
    """
    biceps, triceps, more_active = MUSCLES[action_label]
    drop_by_site = {site: 0.6 * (0.1 + 0.85 * math.exp(-(math.hypot(
        site_position(site)[0] - 66, (site_position(site)[1] - 138) * 1.05) / 74) ** 2)) for site in EEG_NAMES}
    values = dict(
        participant_code="P01", session_number=2, trial_number=1, page="exercise_set",
        cue_label=action_label, set_number=set_number, repetition_number=repetition_number,
        session_time_s=session_time_s, latency_ms=84, is_stand_in=True, action_label=action_label,
        biceps_activity=biceps, triceps_activity=triceps, more_active_muscle=more_active, strongest_activity=4.5,
        fatigue_score=fatigue_score, fatigue_level=level, repetitions_to_high=repetitions_to_high,
        fatigue_trend=trend_until(session_time_s, fatigue_score), borg_ratings=borg_ratings,
        fusion_weight_alpha=alpha, brain_map=drop_by_site, brain_map_movement_count=movement_count)
    return LiveState(**(values | changes))


def sample_state(state_id: str) -> LiveState:
    """Return the sample values of one state of the design brief.

    Inputs: state_id (one of STATE_IDS).
    Output: LiveState.
    Assumptions: none (sample values, not data).
    """
    high = exercise_state(489, 6, 6, "flexion", 0.66, "high", None, 0.60, 10, (2, 4, 5, 6, 6),
                          alerts=(ALERT_HIGH, ALERT_POOR))
    empty = dict(set_number=None, repetition_number=None, action_label=None, fatigue_score=None, fatigue_level=None,
                 repetitions_to_high=None, fatigue_trend=(), borg_ratings=(), fusion_weight_alpha=None, alerts=())
    no_muscle = dict(biceps_activity=None, triceps_activity=None, more_active_muscle=None, brain_map=None,
                     brain_map_movement_count=None)
    all_borg = (2, 4, 5, 6, 6, 7, 7, 8)
    recovery_trend = trend_until(568, 0.76) + ((618, 0.54), (628, 0.60), (668, 0.48))
    popup_alerts = (ALERT_SCORE, ALERT_HIGH, ALERT_POOR)
    states = {
        "live_intro": replace(high, **empty, **no_muscle, page="video", cue_label=None, session_time_s=0),
        "live_baseline": replace(high, **empty, **no_muscle, page="baseline", cue_label="rest", session_time_s=48,
                                 time_left_s=42),
        "live_calibration": replace(high, **(empty | {"repetition_number": 14}), page="decoder_calibration",
                                    session_time_s=170, brain_map_movement_count=8),
        "live_session_1": replace(high, session_number=1, fatigue_score=None, fatigue_level=None,
                                  repetitions_to_high=None, fatigue_trend=(), fusion_weight_alpha=None,
                                  alerts=(ALERT_POOR,)),
        "live_low": exercise_state(333, 1, 3, "flexion", 0.05, "low", 25, 0.23, 4, ()),
        "live_moderate": exercise_state(430, 4, 6, "extension", 0.54, "moderate", 11, 0.53, 11, (2, 4, 5)),
        "live_high": high,
        "live_popup_score": exercise_state(554, 8, 8, "extension", 0.75, "high", None, 0.65, 15, all_borg[:7],
                                           alerts=popup_alerts),
        "live_popup_borg": exercise_state(559, 8, 10, "rest", 0.76, "high", None, 0.66, 20, all_borg,
                                          page="recovery_rest", recovery_rest_number=1, time_left_s=59,
                                          alerts=(ALERT_BORG, *popup_alerts)),
        "live_break": exercise_state(618, 10, 10, "rest", 0.63, "moderate", 4, 0.58, 20,
                                     (1, 2, 4, 4, 5, 5, 6, 6, 6, 6), page="break", cue_label=None,
                                     fatigue_trend=trend_until(618, 0.63, BREAK_SETS)),
        "live_recovery": exercise_state(668, None, None, "rest", 0.48, "moderate", None, 0.49, 10, all_borg,
                                        page="recovery_rest", recovery_rest_number=2, time_left_s=80,
                                        fatigue_trend=recovery_trend,
                                        alerts=(ALERT_BORG, *popup_alerts)),
        "live_poor_signal": replace(high, poor_signal_sites=("C4",)),
        "live_signal_lost": replace(high, is_eeg_signal_lost=True, action_label=None, fatigue_score=None,
                                    fatigue_level=None, repetitions_to_high=None, fatigue_trend=(),
                                    fusion_weight_alpha=None, brain_map=None, brain_map_movement_count=None,
                                    alerts=((489.0, "EEG signal lost"), ALERT_HIGH, ALERT_POOR)),
        "live_end_block_confirm": high,
        "live_stop_confirm": high,
    }
    return states[state_id]


def show_sample(dashboard: OperatorDashboard, state_id: str) -> None:
    """Show one state from a clean window, with its trace choice and its pop-up or question.

    Inputs: dashboard; state_id (one of STATE_IDS).
    Output: None.
    Assumptions: none.
    """
    dashboard.reset()
    if state_id == "live_poor_signal":
        dashboard.traces.set_signal(2, "EEG C4")
    dashboard.show_state(replace(sample_state(state_id), new_samples_uv=sample_signals()))
    dashboard.twin.arm.jump_to(dashboard.twin.arm.target_angle_deg)
    if state_id == "live_popup_score":
        dashboard.show_overexertion()
    elif state_id == "live_popup_borg":
        dashboard.show_overexertion(borg_rating=8)
    elif state_id == "live_end_block_confirm":
        dashboard.ask_end_block()
    elif state_id == "live_stop_confirm":
        dashboard.ask_stop()


def save_screenshots(folder: Path) -> None:
    """Save every state as a 1536 x 864 PNG without opening a window on the screen.

    Inputs: folder (created if missing).
    Output: None; one PNG per state, plus two with 2 and 3 EEG channels.
    Assumptions: none.
    """
    folder.mkdir(parents=True, exist_ok=True)
    dashboard = OperatorDashboard(load_session_config())
    dashboard.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    dashboard.show()
    for state_id in STATE_IDS:
        show_sample(dashboard, state_id)
        QApplication.processEvents()
        dashboard.page.grab().save(str(folder / f"{state_id}.png"))
    for eeg_row_count in (2, 3):  # two extra pictures: more EEG traces
        show_sample(dashboard, "live_high")
        for _ in range(eeg_row_count - 1):
            dashboard.traces.add_eeg()
        QApplication.processEvents()
        dashboard.page.grab().save(str(folder / f"extra_eeg_{eeg_row_count}.png"))
    dashboard.close()


def main() -> int:
    """Read the command line, then save screenshots or open the window."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("state_id", nargs="?", default="live_high", choices=STATE_IDS)
    parser.add_argument("--screenshots", type=Path, metavar="FOLDER")
    arguments = parser.parse_args()
    if arguments.screenshots:
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"  # PNG: one design pixel = one pixel
    app = QApplication(sys.argv[:1])  # the window keeps Windows scaling: 1920 x 1080 at 125 % = 1536 x 864
    if arguments.screenshots:
        save_screenshots(arguments.screenshots)
        return 0
    dashboard = OperatorDashboard(load_session_config())
    state_index = [STATE_IDS.index(arguments.state_id)]

    def step(offset: int) -> None:
        """Go forward or back through the states."""
        state_index[0] = (state_index[0] + offset) % len(STATE_IDS)
        show_sample(dashboard, STATE_IDS[state_index[0]])

    for key, offset in ((Qt.Key.Key_Right, 1), (Qt.Key.Key_Left, -1)):
        QShortcut(QKeySequence(key), dashboard).activated.connect(lambda offset=offset: step(offset))
    QShortcut(QKeySequence(Qt.Key.Key_Q), dashboard).activated.connect(dashboard.close)
    step(0)
    dashboard.showFullScreen()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
