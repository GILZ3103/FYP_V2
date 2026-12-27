"""Subject journey: the order of the pages, cues and markers of one live session (Flow 7.8, subject screen).

No drawing and no clock here: the subject window shows each SessionStep, waits, then asks for the next one.
Marker labels are the vocabulary of source_code/datasets/session_recording.py. "pause_noise" marks the
fatigue form, ready page, break and countdown, where the other hand moves: neither rest nor movement.
"""

import re
from collections.abc import Generator, Mapping
from typing import Any, NamedTuple

import numpy as np

from source_code.datasets.session_recording import CUE_LABELS, borg_marker_label

SECONDS_PER_MINUTE = 60


class SessionStep(NamedTuple):
    """One thing on the screen. duration_s = None waits for a person (Continue, spacebar, Skip or a rating)."""

    page: str
    marker_labels: tuple[str, ...] = ()
    cue_label: str | None = None
    duration_s: float | None = None
    set_number: int | None = None
    repetition_number: int | None = None
    can_skip: bool = False


def validate_session_details(participant_code: str, session_number: int, trial_number: int) -> None:
    """Check page 1 (session details); raise ValueError naming the blank that is wrong.

    Inputs: participant_code (P01, P02, ...; never a name), session_number and trial_number (whole numbers from 1).
    Output: None.
    Assumptions: none.
    """
    if not isinstance(participant_code, str) or not re.fullmatch(r"P[0-9]{2}", participant_code):
        raise ValueError(f"participant code must look like P01, got {participant_code!r}")
    for blank_name, blank_value in (("session number", session_number), ("trial number", trial_number)):
        if type(blank_value) is not int or blank_value < 1:
            raise ValueError(f"{blank_name} must be a whole number from 1, got {blank_value!r}")


def run_session_steps(session_config: Mapping[str, Any], session_number: int,
                      random_generator: np.random.Generator) -> Generator[SessionStep, int | None, None]:
    """Yield pages 2-10 in order. Answer a "fatigue_form" step with .send(borg_rating); use next() otherwise.

    An invalid rating shows the form again. Stop (Esc or operator): the caller calls .close().

    Inputs:
        session_config: dict from config/session.yaml.
        session_number: 1 for the first visit (decides whether the video can be skipped).
        random_generator: seeded numpy Generator (calibration order and rest lengths).
    Output: generator of SessionStep.
    Assumptions: A14, A18, A44.
    """
    # Step 1: pages 2-3: device calibration, video, practice cues (no markers: practice is not data).
    yield SessionStep("device_calibration")
    yield SessionStep("video", can_skip=session_number >= session_config["skip_video_from_session_number"])
    for cue_label in np.resize(CUE_LABELS, session_config["practice_cue_count"]):
        yield SessionStep("practice", cue_label=str(cue_label),
                          duration_s=session_config["live_calibration_cue_duration_s"])

    # Step 2: pages 4-5: ready, countdown, baseline rest.
    yield from _ready_steps(session_config)
    yield SessionStep("baseline", ("baseline_start", "rest"), "rest", session_config["baseline_rest_duration_s"])

    # Step 3: page 6: balanced, shuffled cues, each after a random rest.
    yield from _decoder_calibration_steps(session_config, random_generator)

    # Step 4: pages 7-8: sets run back to back until Borg >= borg_stop_rating (or the max-set guard),
    # with a break after every live_sets_per_block sets (Sponsor, 2026-12-24).
    # ASSUMPTION A14 → Documentation/ASSUMPTIONS.md#a14
    yield from _ready_steps(session_config)
    for set_number in range(1, session_config["live_set_max_count"] + 1):
        yield from _exercise_set_steps(session_config, set_number, session_config["fatigue_set_repetition_count"])
        borg_rating = yield SessionStep("fatigue_form", ("set_end", "pause_noise"), set_number=set_number)
        while type(borg_rating) is not int or not 0 <= borg_rating <= 10:
            borg_rating = yield SessionStep("fatigue_form", set_number=set_number)
        borg_markers = (borg_marker_label(borg_rating),)
        if borg_rating >= session_config["borg_stop_rating"]:
            break
        yield SessionStep("rest", (*borg_markers, "rest"), "rest", session_config["live_inter_set_rest_duration_s"])
        borg_markers = ()
        if set_number % session_config["live_sets_per_block"] == 0 and set_number < session_config["live_set_max_count"]:
            yield from _ready_steps(session_config, "break", set_number)

    # Step 5: page 9: each recovery rest is followed by a short test set, with no Borg rating.
    # ASSUMPTION A18 → Documentation/ASSUMPTIONS.md#a18
    for rest_duration_min in session_config["recovery_rest_durations_min"]:
        yield SessionStep("recovery_rest", (*borg_markers, "recovery_rest_start", "rest"), "rest",
                          rest_duration_min * SECONDS_PER_MINUTE)
        yield from _exercise_set_steps(session_config, None, session_config["recovery_test_set_repetition_count"],
                                       ("recovery_test_start",))
        borg_markers = ("set_end",)

    # Step 6: page 10.
    yield SessionStep("end", (*borg_markers, "rest"))


def _ready_steps(session_config: Mapping[str, Any], page: str = "ready",
                 set_number: int | None = None) -> Generator[SessionStep, None, None]:
    """Yield the ready or break page (waits for the spacebar) and the countdown.

    Inputs: session_config (start_countdown_duration_s), page ("ready" or "break"),
        set_number (sets done so far, shown on the break page).
    Output: two SessionSteps.
    Assumptions: A44.
    """
    # ASSUMPTION A44 → Documentation/ASSUMPTIONS.md#a44
    yield SessionStep(page, ("pause_noise",), set_number=set_number)
    yield SessionStep("countdown", duration_s=session_config["start_countdown_duration_s"])


def _decoder_calibration_steps(session_config: Mapping[str, Any],
                               random_generator: np.random.Generator) -> Generator[SessionStep, None, None]:
    """Yield the decoder calibration cues, same order rule as simulate_session.build_protocol_timeline.

    Inputs: session_config (trial count, cue and rest durations), random_generator (seeded).
    Output: one rest step and one cue step per trial.
    Assumptions: A44.
    """
    cue_order = random_generator.permutation(np.resize(CUE_LABELS, session_config["calibration_trial_count"]))
    rest_low_s, rest_high_s = session_config["live_calibration_rest_range_s"]
    start_markers = ("calibration_start",)
    for cue_label in cue_order:
        yield SessionStep("decoder_calibration", (*start_markers, "rest"), "rest",
                          random_generator.uniform(rest_low_s, rest_high_s))
        yield SessionStep("decoder_calibration", (str(cue_label),), str(cue_label),
                          session_config["live_calibration_cue_duration_s"])
        start_markers = ()


def _exercise_set_steps(session_config: Mapping[str, Any], set_number: int | None, repetition_count: int,
                        start_markers: tuple[str, ...] = ()) -> Generator[SessionStep, None, None]:
    """Yield one set: arrow up (flexion) then arrow down (extension) per repetition.

    The set_end marker goes on the step after the set, because that is when the last arrow ends.

    Inputs: session_config (phase durations), set_number (None in recovery), repetition_count,
        start_markers (labels placed before set_start).
    Output: two SessionSteps per repetition.
    Assumptions: A44.
    """
    start_markers = (*start_markers, "set_start")
    for repetition_number in range(1, repetition_count + 1):
        for cue_label in ("flexion", "extension"):
            yield SessionStep("exercise_set", (*start_markers, cue_label), cue_label,
                              session_config[f"live_{cue_label}_phase_duration_s"], set_number, repetition_number)
            start_markers = ()
