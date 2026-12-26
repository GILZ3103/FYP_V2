"""Values shown on the operator screen (Flow 7.8). No PySide6 here.

Stage 2 adds RealtimePipeline.step(), which builds one LiveState every 125 ms.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class LiveState:
    """One update of view `live`; field names are the design brief's data-field names. None = not known yet.

    Units and values: time_left_s and session_time_s in s; latency_ms in ms; action_label "rest", "flexion" or
    "extension"; biceps_activity / triceps_activity in times resting level (A49); more_active_muscle "biceps",
    "triceps", "equal" or "rest"; fatigue_score f in 0-1; fatigue_level "low", "moderate" or "high";
    fatigue_trend ((session_time_s, f), ...); borg_ratings (int, ...); fusion_weight_alpha 0-1 = EEG share;
    brain_map {site: 8-30 Hz power drop as a fraction 0-0.6} (A47); alerts ((session_time_s, text), ...),
    newest first; page = a page name of session_flow.py.

    Fields the panels need that the brief has no name for:
        recovery_rest_number: 1-based number of the current recovery rest.
        strongest_activity: top of the shared muscle colour scale, times resting level (A49).
        poor_signal_sites: EEG site names with a poor signal.
        is_eeg_signal_lost: True while no EEG arrives.
        new_samples_uv: {signal name as in the trace menu ("Biceps", "EEG C3"): samples in µV since the last state}.
    """

    participant_code: str | None = None
    session_number: int | None = None
    trial_number: int | None = None
    page: str | None = None
    cue_label: str | None = None
    time_left_s: float | None = None
    set_number: int | None = None
    repetition_number: int | None = None
    session_time_s: float | None = None
    latency_ms: float | None = None
    is_stand_in: bool | None = None
    action_label: str | None = None
    biceps_activity: float | None = None
    triceps_activity: float | None = None
    more_active_muscle: str | None = None
    fatigue_score: float | None = None
    fatigue_level: str | None = None
    repetitions_to_high: int | None = None
    fatigue_trend: tuple[tuple[float, float], ...] = ()
    borg_ratings: tuple[int, ...] = ()
    fusion_weight_alpha: float | None = None
    brain_map: Mapping[str, float] | None = None
    brain_map_movement_count: int | None = None
    alerts: tuple[tuple[float, str], ...] = ()
    recovery_rest_number: int | None = None
    strongest_activity: float | None = None
    poor_signal_sites: tuple[str, ...] = ()
    is_eeg_signal_lost: bool = False
    new_samples_uv: Mapping[str, np.ndarray] = field(default_factory=dict)


def empty_panel_reason(live_state: LiveState, panel: str) -> str | None:
    """Return why a panel is empty, or None if it has content.

    Inputs: live_state; panel "action", "fatigue", "muscle" or "brain".
    Output: the exact text of the design brief, or None.
    Assumptions: none.
    """
    # Step 1: a lost EEG empties everything that is calculated from it; the muscle panel goes on.
    if live_state.is_eeg_signal_lost and panel != "muscle":
        return "EEG signal lost"
    # Step 2: nothing can be calculated before the baseline, and no action before the decoder calibration.
    if live_state.page in ("video", "baseline"):
        return "Starts after baseline" if panel in ("muscle", "brain") else "Starts after calibration"
    if live_state.page == "decoder_calibration" and panel in ("action", "fatigue"):
        return "Starts after calibration"
    # Step 3: the fatigue score needs session 1 as training data.
    if panel == "fatigue" and live_state.session_number == 1:
        return "Fatigue score starts in session 2"
    return None
