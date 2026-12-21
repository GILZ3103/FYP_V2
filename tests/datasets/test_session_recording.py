"""Unit tests for source_code/datasets/session_recording.py (REQ-M1-01).

Flow 7.2, stage 7: one container, saved to one .npz file and loaded back unchanged.
"""

import numpy as np
import pytest

from source_code.datasets.session_recording import (
    Marker,
    SessionRecording,
    borg_marker_label,
    is_valid_marker_label,
    load_session_recording,
    save_session_recording,
)

EEG_SITES = ["FC3", "C3", "Cz"]


def make_recording(**field_overrides):
    """Return a small valid SessionRecording (2 s of 500 Hz EEG, 1000 Hz EMG); field_overrides replace fields."""
    random_generator = np.random.default_rng(7)
    recording_fields = dict(
        eeg_uv=random_generator.standard_normal((3, 1000)),
        eeg_sampling_rate_hz=500,
        eeg_channel_names=list(EEG_SITES),
        emg_uv=random_generator.standard_normal((2, 2000)),
        emg_sampling_rate_hz=1000,
        emg_channel_names=["biceps", "triceps"],
        markers=[Marker(0.0, "rest"), Marker(0.5, "set_start"), Marker(0.5, "flexion"),
                 Marker(1.25, "extension"), Marker(1.999, "borg:7")],
        source="simulator",
        participant_code="SIM-7",
        fatigue_true=np.linspace(0.0, 1.0, 2000),
        fatigue_time_s=np.arange(2000) / 1000,
    )
    recording_fields.update(field_overrides)
    return SessionRecording(**recording_fields)


def assert_recordings_identical(first_recording, second_recording):
    """Assert every field of two recordings is identical (arrays by np.array_equal)."""
    for array_field in ("eeg_uv", "emg_uv"):
        assert np.array_equal(getattr(first_recording, array_field), getattr(second_recording, array_field))
    for plain_field in ("eeg_sampling_rate_hz", "eeg_channel_names", "emg_sampling_rate_hz", "emg_channel_names",
                        "markers", "source", "participant_code", "missing_eeg_channel_names"):
        assert getattr(first_recording, plain_field) == getattr(second_recording, plain_field), plain_field
    for optional_field in ("fatigue_true", "fatigue_time_s"):
        first_value, second_value = getattr(first_recording, optional_field), getattr(second_recording, optional_field)
        assert (first_value is None and second_value is None) or np.array_equal(first_value, second_value)


# REQ-M1-01: save -> load gives identical arrays, names, rates, markers.

def test_round_trip_is_exact(tmp_path):
    """REQ-M1-01: a recording with true F saved and loaded back is identical in every field."""
    recording = make_recording()
    save_session_recording(recording, tmp_path / "session.npz")
    assert_recordings_identical(recording, load_session_recording(tmp_path / "session.npz"))


def test_round_trip_without_fatigue_with_native_rates_and_missing_sites(tmp_path):
    """REQ-M1-01, A29: Biomed_SPC-like data (250 Hz EEG, one 2000 Hz EMG channel, missing sites, no F) round-trips."""
    random_generator = np.random.default_rng(3)
    recording = make_recording(
        eeg_uv=random_generator.standard_normal((3, 500)), eeg_sampling_rate_hz=250,
        emg_uv=random_generator.standard_normal((1, 4000)), emg_sampling_rate_hz=2000, emg_channel_names=["biceps"],
        fatigue_true=None, fatigue_time_s=None, missing_eeg_channel_names=["CPz"], source="biomed_spc",
        participant_code="P01",
    )
    save_session_recording(recording, tmp_path / "session.npz")
    loaded_recording = load_session_recording(tmp_path / "session.npz")
    assert_recordings_identical(recording, loaded_recording)
    assert loaded_recording.fatigue_true is None


def test_file_is_written_at_the_exact_path(tmp_path):
    """REQ-M1-01: the file name is used as given (numpy would otherwise append .npz)."""
    save_session_recording(make_recording(), tmp_path / "session.recording")
    assert (tmp_path / "session.recording").is_file()


def test_duration_is_the_longer_block():
    """REQ-M1-01: duration_s = max(EEG samples / rate, EMG samples / rate)."""
    assert make_recording().duration_s == 2.0


def test_marker_pairs_are_normalised_to_markers():
    """REQ-M1-01: plain (time_s, label) pairs become Marker objects with float time."""
    recording = make_recording(markers=[(1, "rest")])
    assert recording.markers == [Marker(1.0, "rest")]
    assert isinstance(recording.markers[0], Marker)


# REQ-M1-01: rejects mismatched shapes / channel counts and other inconsistent fields.

@pytest.mark.parametrize(
    ("field_overrides", "expected_message_text"),
    [
        pytest.param({"eeg_channel_names": ["FC3", "C3"]}, "3 channels but 2", id="eeg-count"),
        pytest.param({"emg_channel_names": ["biceps"]}, "2 channels but 1", id="emg-count"),
        pytest.param({"eeg_uv": np.zeros(1000)}, "2-D", id="eeg-1d"),
        pytest.param({"eeg_channel_names": ["C3", "C3", "Cz"]}, "duplicates", id="duplicate-name"),
        pytest.param({"eeg_channel_names": "C3"}, "list of strings", id="names-as-text"),
        pytest.param({"eeg_sampling_rate_hz": 0}, "eeg_sampling_rate_hz", id="zero-rate"),
        pytest.param({"emg_sampling_rate_hz": float("nan")}, "emg_sampling_rate_hz", id="nan-rate"),
        pytest.param({"emg_sampling_rate_hz": True}, "emg_sampling_rate_hz", id="bool-rate"),
        pytest.param({"markers": [Marker(2.0, "rest")]}, "outside", id="marker-at-end"),
        pytest.param({"markers": [Marker(-0.1, "rest")]}, "outside", id="marker-negative"),
        pytest.param({"markers": [Marker(0.1, "flex")]}, "vocabulary", id="marker-unknown-label"),
        pytest.param({"fatigue_time_s": None}, "both", id="fatigue-without-time"),
        pytest.param({"fatigue_true": np.full(2000, 1.5)}, "within", id="fatigue-above-1"),
        pytest.param({"missing_eeg_channel_names": ["C3"]}, "present", id="missing-but-present"),
    ],
)
def test_inconsistent_recording_is_rejected(field_overrides, expected_message_text):
    """REQ-M1-01: each inconsistent field raises ValueError with a clear message."""
    with pytest.raises(ValueError, match=expected_message_text):
        make_recording(**field_overrides)


@pytest.mark.parametrize(
    ("label", "is_valid"),
    [("rest", True), ("flexion", True), ("extension", True), ("error", True), ("set_end", True),
     ("borg:0", True), ("borg:10", True), ("borg:", False), ("borg:-1", False), ("borg:x", False),
     ("Rest", False), (7, False)],
)
def test_marker_vocabulary(label, is_valid):
    """REQ-M1-01: cue, event and borg:<integer> labels are valid; anything else is not."""
    assert is_valid_marker_label(label) is is_valid


def test_borg_marker_label():
    """REQ-M1-05: Borg rating 7 becomes the label "borg:7"."""
    assert borg_marker_label(7) == "borg:7"


@pytest.mark.parametrize("borg_rating", range(11))
def test_borg_label_round_trips_for_0_to_10(tmp_path, borg_rating):
    """F1: every Borg rating 0-10 (one and two digits) is a valid label and survives save / load."""
    label = borg_marker_label(borg_rating)
    assert is_valid_marker_label(label) and int(label.split(":")[1]) == borg_rating
    save_session_recording(make_recording(markers=[Marker(0.5, label)]), tmp_path / "borg.npz")
    assert load_session_recording(tmp_path / "borg.npz").markers == [Marker(0.5, label)]


def test_borg_label_rejects_non_ascii_digits():
    """F1: "borg:²" is not a rating (str.isdigit alone would accept it)."""
    assert not is_valid_marker_label("borg:²")


def test_load_errors_name_the_file_and_the_problem(tmp_path):
    """F2: missing, corrupt and incomplete .npz files raise ValueError naming the file, not KeyError/BadZipFile."""
    with pytest.raises(ValueError, match=r"absent\.npz.*not found"):
        load_session_recording(tmp_path / "absent.npz")

    (tmp_path / "corrupt.npz").write_bytes(b"this is not a zip archive")
    with pytest.raises(ValueError, match=r"corrupt\.npz.*not a valid"):
        load_session_recording(tmp_path / "corrupt.npz")

    np.savez(tmp_path / "incomplete.npz", eeg_uv=np.zeros((1, 4)))
    with pytest.raises(ValueError, match=r"incomplete\.npz.*missing entry"):
        load_session_recording(tmp_path / "incomplete.npz")
