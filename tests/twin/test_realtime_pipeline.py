"""Unit tests for the screen values (Flow 7.8)."""

import pytest

from source_code.twin.realtime_pipeline import LiveState, empty_panel_reason


@pytest.mark.parametrize("state, expected", [
    (LiveState(page="video"), ("Starts after calibration", "Starts after calibration", "Starts after baseline",
                               "Starts after baseline")),
    (LiveState(page="decoder_calibration"), ("Starts after calibration", "Starts after calibration", None, None)),
    (LiveState(page="exercise_set", session_number=1), (None, "Fatigue score starts in session 2", None, None)),
    (LiveState(page="exercise_set", is_eeg_signal_lost=True),
     ("EEG signal lost", "EEG signal lost", None, "EEG signal lost")),
    (LiveState(page="exercise_set", session_number=2), (None, None, None, None)),
])
def test_empty_panel_reason(state, expected):
    assert tuple(empty_panel_reason(state, panel) for panel in ("action", "fatigue", "muscle", "brain")) == expected
