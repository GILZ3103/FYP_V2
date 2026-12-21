"""Unit tests for source_code/acquisition/file_replay.py (REQ-M1-08, REQ-M1-09).

Flow 7.2, stage 6 + section 14 check "replayed markers line up with samples within 1 sample;
rate and channel checks fire". Uses a real local LSL loopback (pylsl), at real speed.
"""

import threading
import uuid

import numpy as np
import pytest

from source_code.acquisition.file_replay import receive_replayed_session, replay_session_recording
from source_code.common.config_loader import ConfigValidationError, load_session_config
from source_code.datasets.session_recording import SessionRecording, load_session_recording, save_session_recording
from source_code.datasets.simulator.simulate_session import simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config

REPLAY_DURATION_S = 3.0
FAILURE_CASE_DURATION_S = 0.5
SHORT_WAIT_TIMEOUT_S = 1.0


@pytest.fixture(scope="module")
def session_config():
    """config/session.yaml."""
    return load_session_config()


@pytest.fixture(scope="module")
def three_second_recording(session_config):
    """The first 3 s of a simulated session with short calibration trials (many cues in 3 s)."""
    fast_session_config = dict(session_config, baseline_rest_duration_s=0.5, calibration_trial_count=6,
                               fatigue_set_repetition_count=1, recovery_rest_durations_min=[0.01],
                               recovery_test_set_repetition_count=1)
    fast_simulator_config = dict(load_simulator_config(), calibration_rest_duration_range_s=[0.3, 0.6],
                                 calibration_cue_duration_s=0.4, fatigue_rise_time_constant_s=1.0)
    return crop_recording(simulate_session(fast_session_config, fast_simulator_config, 41), REPLAY_DURATION_S)


def crop_recording(recording, duration_s, **field_overrides):
    """Return the first duration_s seconds of a recording as a new SessionRecording (no fatigue curve)."""
    recording_fields = dict(
        eeg_uv=recording.eeg_uv[:, :round(duration_s * recording.eeg_sampling_rate_hz)],
        eeg_sampling_rate_hz=recording.eeg_sampling_rate_hz,
        eeg_channel_names=recording.eeg_channel_names,
        emg_uv=recording.emg_uv[:, :round(duration_s * recording.emg_sampling_rate_hz)],
        emg_sampling_rate_hz=recording.emg_sampling_rate_hz,
        emg_channel_names=recording.emg_channel_names,
        markers=[marker for marker in recording.markers if marker.time_s < duration_s],
        source=recording.source,
        participant_code=recording.participant_code,
    )
    recording_fields.update(field_overrides)
    return SessionRecording(**recording_fields)


def replay_and_receive(recording, session_config, consumer_wait_timeout_s):
    """Replay recording in a background thread and receive it in this thread; return the received recording."""
    stream_name_prefix = "fyp_test_" + uuid.uuid4().hex[:8]
    replay_thread = threading.Thread(
        target=replay_session_recording, args=(recording, session_config, stream_name_prefix),
        kwargs={"consumer_wait_timeout_s": consumer_wait_timeout_s}, daemon=True,
    )
    replay_thread.start()
    try:
        return receive_replayed_session(stream_name_prefix, session_config, recording.duration_s,
                                        resolve_timeout_s=SHORT_WAIT_TIMEOUT_S * 5)
    finally:
        replay_thread.join(timeout=recording.duration_s + consumer_wait_timeout_s + SHORT_WAIT_TIMEOUT_S * 5)


def test_simulator_file_replay_round_trip(tmp_path, three_second_recording, session_config):
    """REQ-M1-08/09: simulator -> file -> LSL replay -> SessionRecording: equal samples, markers within 1 sample."""
    # simulator -> SessionRecording -> file -> SessionRecording
    save_session_recording(three_second_recording, tmp_path / "replay_source.npz")
    stored_recording = load_session_recording(tmp_path / "replay_source.npz")
    assert len(stored_recording.markers) >= 8

    # -> LSL replay -> SessionRecording
    received_recording = replay_and_receive(stored_recording, session_config, SHORT_WAIT_TIMEOUT_S * 5)

    # same samples, names, rates, identity
    assert np.array_equal(received_recording.eeg_uv, stored_recording.eeg_uv)
    assert np.array_equal(received_recording.emg_uv, stored_recording.emg_uv)
    assert received_recording.eeg_channel_names == stored_recording.eeg_channel_names
    assert received_recording.emg_channel_names == stored_recording.emg_channel_names
    assert received_recording.eeg_sampling_rate_hz == stored_recording.eeg_sampling_rate_hz
    assert received_recording.emg_sampling_rate_hz == stored_recording.emg_sampling_rate_hz
    assert (received_recording.source, received_recording.participant_code) == (
        stored_recording.source, stored_recording.participant_code)

    # same markers, each on the same EEG and EMG sample within 1 sample
    assert [marker.label for marker in received_recording.markers] == [
        marker.label for marker in stored_recording.markers]
    for sampling_rate_hz in (stored_recording.eeg_sampling_rate_hz, stored_recording.emg_sampling_rate_hz):
        for received_marker, stored_marker in zip(received_recording.markers, stored_recording.markers, strict=True):
            assert abs(round(received_marker.time_s * sampling_rate_hz)
                       - round(stored_marker.time_s * sampling_rate_hz)) <= 1


def test_wrong_eeg_channel_list_stops_the_receiver(three_second_recording, session_config):
    """REQ-M1-08, A25: a stream whose EEG labels differ from config (C3 renamed P3) raises ConfigValidationError."""
    renamed_channels = ["P3" if channel_name == "C3" else channel_name
                        for channel_name in three_second_recording.eeg_channel_names]
    wrong_channel_recording = crop_recording(three_second_recording, FAILURE_CASE_DURATION_S,
                                             eeg_channel_names=renamed_channels)
    with pytest.raises(ConfigValidationError, match="P3"):
        replay_and_receive(wrong_channel_recording, session_config, SHORT_WAIT_TIMEOUT_S)


def test_emg_below_1000_hz_stops_the_receiver(three_second_recording, session_config):
    """REQ-M1-08, A7: a 500 Hz EMG stream raises ConfigValidationError naming 500 and 1000."""
    slow_emg_recording = crop_recording(
        three_second_recording, FAILURE_CASE_DURATION_S,
        emg_uv=three_second_recording.emg_uv[:, :round(FAILURE_CASE_DURATION_S * 500)], emg_sampling_rate_hz=500,
    )
    with pytest.raises(ConfigValidationError, match="500") as raised_error:
        replay_and_receive(slow_emg_recording, session_config, SHORT_WAIT_TIMEOUT_S)
    assert "1000" in str(raised_error.value)


def test_unequal_eeg_emg_length_each_stream_ends_at_its_own_end(three_second_recording, session_config):
    """F4: EMG 2 s, EEG 3 s: each stream stops at its own end; markers stay within 1 sample."""
    emg_duration_s = 2.0
    unequal_recording = crop_recording(
        three_second_recording, REPLAY_DURATION_S,
        emg_uv=three_second_recording.emg_uv[:, :round(emg_duration_s * three_second_recording.emg_sampling_rate_hz)],
    )
    stream_name_prefix = "fyp_test_" + uuid.uuid4().hex[:8]
    replay_thread = threading.Thread(
        target=replay_session_recording, args=(unequal_recording, session_config, stream_name_prefix),
        kwargs={"consumer_wait_timeout_s": SHORT_WAIT_TIMEOUT_S * 5}, daemon=True,
    )
    replay_thread.start()
    received_recording = receive_replayed_session(
        stream_name_prefix, session_config, unequal_recording.duration_s,
        resolve_timeout_s=SHORT_WAIT_TIMEOUT_S * 5, emg_duration_s=emg_duration_s)
    replay_thread.join(timeout=REPLAY_DURATION_S + SHORT_WAIT_TIMEOUT_S * 10)

    assert np.array_equal(received_recording.eeg_uv, unequal_recording.eeg_uv)
    assert np.array_equal(received_recording.emg_uv, unequal_recording.emg_uv)
    assert [marker.label for marker in received_recording.markers] == [m.label for m in unequal_recording.markers]
    for received_marker, stored_marker in zip(received_recording.markers, unequal_recording.markers, strict=True):
        assert abs(received_marker.time_s - stored_marker.time_s) <= 1.0 / unequal_recording.eeg_sampling_rate_hz
