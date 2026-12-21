"""Unit tests for source_code/datasets/simulator/simulate_session.py (REQ-M1-02, REQ-M1-04, REQ-M1-05).

A shortened section-11 protocol (smaller protocol constants) keeps the suite fast; the
fatigue block itself is unchanged (sets of 10 repetitions until Borg >= 8).
"""

import numpy as np
import pytest

from source_code.common.config_loader import load_session_config
from source_code.datasets.session_recording import CUE_LABELS
from source_code.datasets.simulator.fatigue_curve import borg_rating_from_fatigue, simulate_fatigue_curve
from source_code.datasets.simulator.simulate_session import build_protocol_timeline, simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config

TEST_SEED = 11
SHORT_PROTOCOL_OVERRIDES = {
    "baseline_rest_duration_s": 4,
    "calibration_trial_count": 9,
    "recovery_rest_durations_min": [0.1, 0.2, 0.3],
    "recovery_test_set_repetition_count": 2,
}


@pytest.fixture(scope="module")
def session_config():
    """config/session.yaml with the short-protocol overrides."""
    return dict(load_session_config(), **SHORT_PROTOCOL_OVERRIDES)


@pytest.fixture(scope="module")
def simulator_config():
    """config/simulator.yaml."""
    return load_simulator_config()


@pytest.fixture(scope="module")
def simulated_recording(session_config, simulator_config):
    """One simulated short session (seed TEST_SEED)."""
    return simulate_session(session_config, simulator_config, TEST_SEED)


@pytest.fixture(scope="module")
def protocol_phases(session_config, simulator_config):
    """The protocol phases behind simulated_recording (the timeline uses the seeded generator first)."""
    return build_protocol_timeline(session_config, simulator_config, np.random.default_rng(TEST_SEED))[0]


def marker_times(recording, label):
    """Times in seconds of every marker with this label."""
    return [marker.time_s for marker in recording.markers if marker.label == label]


def fatigue_block_set_bounds_s(recording):
    """(set_start, set_end) times of the fatigue-block sets (before the first recovery rest)."""
    first_recovery_s = marker_times(recording, "recovery_rest_start")[0]
    return [(start_s, end_s) for start_s, end_s in zip(marker_times(recording, "set_start"),
                                                         marker_times(recording, "set_end"), strict=True)
            if end_s <= first_recovery_s]


def fatigue_between(recording, start_s, end_s):
    """Stored true F on the samples inside [start_s, end_s]."""
    in_window = (recording.fatigue_time_s >= start_s) & (recording.fatigue_time_s <= end_s)
    return recording.fatigue_true[in_window]


# REQ-M1-04 / REQ-M1-03: channels and native rates come from config.

def test_signal_layout_matches_config(simulated_recording, session_config):
    """REQ-M1-04/03: 16 EEG channels in config order at 500 Hz; biceps + triceps at 1000 Hz; equal durations."""
    assert simulated_recording.eeg_channel_names == session_config["eeg_channel_names"]
    assert simulated_recording.eeg_uv.shape[0] == 16
    assert simulated_recording.eeg_sampling_rate_hz == 500
    assert simulated_recording.emg_channel_names == ["biceps", "triceps"]
    assert simulated_recording.emg_sampling_rate_hz == 1000
    assert simulated_recording.eeg_uv.shape[1] / 500 == pytest.approx(simulated_recording.emg_uv.shape[1] / 1000,
                                                                      abs=1e-3)
    assert simulated_recording.source == "simulator"


# REQ-M1-02: the simulator stores the known F(t).

def test_stored_fatigue_equals_fatigue_curve(simulated_recording, protocol_phases, simulator_config):
    """REQ-M1-02: stored F equals simulate_fatigue_curve on the same protocol and time base exactly."""
    expected_fatigue = simulate_fatigue_curve(protocol_phases, simulated_recording.fatigue_time_s, simulator_config)
    assert np.array_equal(simulated_recording.fatigue_true, expected_fatigue)
    assert simulated_recording.fatigue_true.min() >= 0.0 and simulated_recording.fatigue_true.max() <= 1.0


def test_fatigue_is_zero_before_the_fatigue_block(simulated_recording):
    """REQ-M1-02, A2: baseline and calibration are unloaded, so F = 0 until the first set starts."""
    first_set_start_s = marker_times(simulated_recording, "set_start")[0]
    assert np.all(fatigue_between(simulated_recording, 0.0, first_set_start_s) == 0.0)


def test_fatigue_rises_within_every_set(simulated_recording):
    """REQ-M1-02: inside every set (fatigue and recovery test) F never falls and ends higher than it starts."""
    for set_start_s, set_end_s in zip(marker_times(simulated_recording, "set_start"),
                                      marker_times(simulated_recording, "set_end"), strict=True):
        fatigue_in_set = fatigue_between(simulated_recording, set_start_s, set_end_s)
        assert np.all(np.diff(fatigue_in_set) >= 0)
        assert fatigue_in_set[-1] > fatigue_in_set[0]


def test_set_end_fatigue_rises_across_fatigue_sets(simulated_recording):
    """REQ-M1-02: F at the end of each fatigue-block set is higher than at the end of the set before."""
    set_end_fatigue = [fatigue_between(simulated_recording, start_s, end_s)[-1]
                       for start_s, end_s in fatigue_block_set_bounds_s(simulated_recording)]
    assert len(set_end_fatigue) >= 2
    assert np.all(np.diff(set_end_fatigue) > 0)


def test_fatigue_falls_in_every_recovery_rest(simulated_recording):
    """REQ-M1-02: during each recovery rest F never rises and ends lower than it starts."""
    for rest_start_s, test_start_s in zip(marker_times(simulated_recording, "recovery_rest_start"),
                                          marker_times(simulated_recording, "recovery_test_start"), strict=True):
        fatigue_in_rest = fatigue_between(simulated_recording, rest_start_s, test_start_s)
        assert np.all(np.diff(fatigue_in_rest) <= 0)
        assert fatigue_in_rest[-1] < fatigue_in_rest[0]


# REQ-M1-05: labels: cues, set start / end, Borg derived from F.

def test_calibration_cues(simulated_recording, session_config):
    """REQ-M1-05: calibration holds the balanced flexion / extension cue counts for calibration_trial_count trials."""
    calibration_start_s = marker_times(simulated_recording, "calibration_start")[0]
    first_set_start_s = marker_times(simulated_recording, "set_start")[0]
    expected_cues = list(np.resize(CUE_LABELS, session_config["calibration_trial_count"]))
    for cue_label in ("flexion", "extension"):
        cue_count = sum(calibration_start_s <= time_s < first_set_start_s
                        for time_s in marker_times(simulated_recording, cue_label))
        assert cue_count == expected_cues.count(cue_label)


def test_every_set_has_its_repetitions(simulated_recording, session_config):
    """REQ-M1-05: each fatigue set has 10 flexion + 10 extension cues; each recovery test set has 2 + 2."""
    fatigue_set_count = len(fatigue_block_set_bounds_s(simulated_recording))
    set_bounds_s = list(zip(marker_times(simulated_recording, "set_start"),
                            marker_times(simulated_recording, "set_end"), strict=True))
    for set_idx, (set_start_s, set_end_s) in enumerate(set_bounds_s):
        expected_repetitions = (session_config["fatigue_set_repetition_count"] if set_idx < fatigue_set_count
                                else session_config["recovery_test_set_repetition_count"])
        for cue_label in ("flexion", "extension"):
            assert sum(set_start_s <= time_s < set_end_s
                       for time_s in marker_times(simulated_recording, cue_label)) == expected_repetitions
    assert len(set_bounds_s) - fatigue_set_count == len(session_config["recovery_rest_durations_min"])


def test_borg_follows_fatigue_and_stops_the_block(simulated_recording, protocol_phases, simulator_config,
                                                   session_config):
    """REQ-M1-05: Borg at each set end = rule(F); the fatigue block stops at the first Borg >= borg_stop_rating."""
    borg_markers = [marker for marker in simulated_recording.markers if marker.label.startswith("borg:")]
    # D1: Borg only after fatigue sets, none after the recovery test sets.
    set_end_times_s = marker_times(simulated_recording, "set_end")[:len(fatigue_block_set_bounds_s(simulated_recording))]
    assert [marker.time_s for marker in borg_markers] == set_end_times_s
    for borg_marker in borg_markers:
        fatigue_at_end = simulate_fatigue_curve(protocol_phases, np.array([borg_marker.time_s]), simulator_config)[0]
        assert borg_marker.label == f"borg:{borg_rating_from_fatigue(fatigue_at_end, session_config)}"
    fatigue_block_borg = [int(marker.label.split(":")[1]) for marker in borg_markers]
    assert fatigue_block_borg[-1] >= session_config["borg_stop_rating"]
    assert all(borg_rating < session_config["borg_stop_rating"] for borg_rating in fatigue_block_borg[:-1])


def test_max_set_guard_ends_the_fatigue_block(session_config, simulator_config):
    """REQ-M1-05: when Borg can never reach the stop rating, the block ends after fatigue_set_max_count sets."""
    weak_borg_config = dict(simulator_config, fatigue_rise_time_constant_s=1e6, fatigue_set_max_count=2)
    with pytest.warns(UserWarning, match="max-set guard"):   # F12: truncation is visible
        protocol_phases, markers = build_protocol_timeline(session_config, weak_borg_config, np.random.default_rng(0))
    set_start_count = sum(marker.label == "set_start" for marker in markers)
    assert set_start_count == 2 + len(session_config["recovery_rest_durations_min"])


# Same seed -> identical output.

def test_same_seed_gives_identical_output_and_other_seed_differs(session_config, simulator_config):
    """Same seed -> identical EEG, EMG, F and markers; a different seed changes the signals."""
    fast_session_config = dict(session_config, calibration_trial_count=3)
    fast_simulator_config = dict(simulator_config, fatigue_rise_time_constant_s=5.0)
    first_recording = simulate_session(fast_session_config, fast_simulator_config, 5)
    repeat_recording = simulate_session(fast_session_config, fast_simulator_config, 5)
    other_recording = simulate_session(fast_session_config, fast_simulator_config, 6)
    assert np.array_equal(first_recording.eeg_uv, repeat_recording.eeg_uv)
    assert np.array_equal(first_recording.emg_uv, repeat_recording.emg_uv)
    assert np.array_equal(first_recording.fatigue_true, repeat_recording.fatigue_true)
    assert first_recording.markers == repeat_recording.markers
    assert first_recording.eeg_uv.shape != other_recording.eeg_uv.shape or not np.array_equal(
        first_recording.eeg_uv, other_recording.eeg_uv)


def test_default_session_borg_list(simulated_recording):
    """D1: the default session's Borg ratings are 2,4,5,6,6,7,7,8 (development check, simulated data)."""
    borg_ratings = [int(marker.label[5:]) for marker in simulated_recording.markers if marker.label.startswith("borg:")]
    assert borg_ratings == [2, 4, 5, 6, 6, 7, 7, 8]
