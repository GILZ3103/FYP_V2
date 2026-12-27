"""Unit tests for the M2 evaluation checks (REQ-M2-09 simulator run, REQ-M2-10 blink leak)."""

import numpy as np
import pytest

from source_code.common.bandpass_filter import bandpass_filter_zero_phase
from source_code.common.config_loader import load_session_config
from source_code.datasets.session_recording import Marker, SessionRecording
from source_code.datasets.simulator.simulate_session import simulate_session
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.eeg.prefilter.eeg_prefilter import filter_eeg_recording
from source_code.evaluation.prefilter_checks import (
    blink_leak_ratio, cut_epochs, detect_blinks, mains_leftover_db, median_frequency_by_level, simulator_numbers,
)

EYE_RATE_HZ = 250.0
BLINK_TIMES_S = np.arange(5.0, 95.0, 3.0)   # 30 blinks, then a blink-free end
RECORDING_LENGTH_S = 120.0


@pytest.fixture(scope="module")
def session_config():
    """config/session.yaml loaded through the validating loader."""
    return load_session_config()


def make_eye_signal(blink_height_uv=300.0, blink_width_s=0.25, noise_sd_uv=3.0):
    """Eye signal in µV at 250 Hz: one raised-cosine blink per BLINK_TIMES_S on Gaussian noise."""
    time_s = np.arange(round(RECORDING_LENGTH_S * EYE_RATE_HZ)) / EYE_RATE_HZ
    eye_uv = np.random.default_rng(1).normal(0.0, noise_sd_uv, time_s.size) if noise_sd_uv else np.zeros(time_s.size)
    for blink_time_s in BLINK_TIMES_S:
        offset_s = time_s - blink_time_s
        inside = np.abs(offset_s) < blink_width_s / 2
        eye_uv[inside] += blink_height_uv * 0.5 * (1 + np.cos(2 * np.pi * offset_s[inside] / blink_width_s))
    return eye_uv


def test_blink_detection_finds_every_blink_and_nothing_else(session_config):
    """REQ-M2-10: 30 known blinks are found within 50 ms; the blink-free end has none."""
    _, blink_samples = detect_blinks(make_eye_signal(), EYE_RATE_HZ, session_config)
    assert blink_samples.size == BLINK_TIMES_S.size
    np.testing.assert_allclose(blink_samples / EYE_RATE_HZ, BLINK_TIMES_S, atol=0.05)


def test_blink_leak_ratio_matches_hand_value(session_config):
    """REQ-M2-10: 10 % of the blink on FC1 only gives 15/16 of it at FC1 and 1/16 elsewhere after CAR."""
    # Step 1: known leak on one site; tiny eye noise only so that the MAD threshold is above zero.
    eye_uv = make_eye_signal(noise_sd_uv=0.01)
    leak_row = session_config["eeg_channel_names"].index("FC1")
    eeg_uv = np.zeros((16, eye_uv.size))
    eeg_uv[leak_row] = 0.1 * eye_uv

    # Step 2: hand value = peak of the 4-40 Hz blink over the peak of the 1-10 Hz blink, times 10 %.
    eye_filtered_uv, blink_samples = detect_blinks(eye_uv, EYE_RATE_HZ, session_config)
    peak_4_40_uv = np.abs(bandpass_filter_zero_phase(
        eye_uv[None, :], EYE_RATE_HZ, session_config["eeg_bandpass_freq_hz"], session_config["filter_order"])).max()
    expected_at_leak = 0.1 * peak_4_40_uv / eye_filtered_uv.max()

    # Step 3: the check gives the same numbers.
    epoch_s, blink_times_s = session_config["blink_epoch_s"], blink_samples / EYE_RATE_HZ
    referenced_uv = filter_eeg_recording(eeg_uv, EYE_RATE_HZ, session_config, filter_mode="zero_phase")[1]
    ratios = blink_leak_ratio(
        cut_epochs(referenced_uv, session_config["eeg_sampling_rate_hz"], blink_times_s, epoch_s),
        cut_epochs(eye_filtered_uv[None, :], EYE_RATE_HZ, blink_times_s, epoch_s), epoch_s,
    )
    assert ratios.shape == (16,)
    assert ratios[leak_row] == pytest.approx(expected_at_leak * 15 / 16, rel=0.05)
    np.testing.assert_allclose(np.delete(ratios, leak_row), expected_at_leak / 16, rtol=0.05)


def test_mains_leftover_is_below_minus_30_db(session_config):
    """REQ-M2-09: the 50 Hz line drops by at least 30 dB in both chains; a 49.9 Hz line drops less in the EMG."""
    exact_db = mains_leftover_db(50.0, session_config)
    drifted_db = mains_leftover_db(49.9, session_config)
    assert set(exact_db) == {"EEG offline", "EEG live", "EMG offline", "EMG live"}
    assert max(exact_db.values()) <= -30.0
    assert drifted_db["EMG live"] == pytest.approx(-18.5, abs=1.0)   # A38


def test_median_frequency_reads_flexion_windows_only(session_config):
    """REQ-M2-09: a weak 60 Hz flexion tone gives 60 Hz although rest and extension hold a stronger 120 Hz tone."""
    # Step 1: 4 s phases; the flexion tone is the weakest part, so an amplitude limit would pick the wrong windows.
    phase_labels = ["rest", "flexion", "extension"] * 4
    time_s = np.arange(4000 * len(phase_labels)) / 1000.0
    is_flexion = np.repeat([label == "flexion" for label in phase_labels], 4000)
    emg_uv = np.where(is_flexion, 5 * np.sin(2 * np.pi * 60 * time_s), 50 * np.sin(2 * np.pi * 120 * time_s))
    recording = SessionRecording(
        eeg_uv=np.zeros((16, time_s.size // 2)), eeg_sampling_rate_hz=500.0,
        eeg_channel_names=session_config["eeg_channel_names"],
        emg_uv=np.stack([emg_uv, emg_uv]), emg_sampling_rate_hz=1000.0, emg_channel_names=["biceps", "triceps"],
        markers=[Marker(4.0 * index, label) for index, label in enumerate(phase_labels)], source="simulator",
        participant_code="SIM-0", fatigue_true=np.zeros(time_s.size), fatigue_time_s=time_s,
    )

    # Step 2: only windows whose middle is inside a flexion phase count; the few at the edges still hold some 120 Hz.
    config = {**session_config, "fatigue_window_length_s": 0.5}
    (level, window_count, before_hz, after_hz), = median_frequency_by_level(recording, config)
    assert level == "low"
    assert 24 <= window_count <= 32
    assert before_hz == pytest.approx(60.0, abs=4.0)
    assert after_hz == pytest.approx(60.0, abs=4.0)


def test_simulator_numbers_meet_the_window_and_unit_checks(session_config):
    """REQ-M2-09: on a short simulated session no window is flagged, EEG and EMG windows pair up, SD is in µV range."""
    short_config = {**session_config, "baseline_rest_duration_s": 10, "calibration_trial_count": 6,
                    "recovery_rest_durations_min": [0.1]}
    numbers = simulator_numbers(simulate_session(short_config, load_simulator_config()), short_config)
    assert numbers["flagged"] == {"decoder": 0, "erd": 0}
    assert numbers["window_count"] == numbers["expected_window_count"]
    assert numbers["max_pair_difference_ms"] <= 1.0 + 1e-6   # half an EEG sample (A35)
    assert numbers["max_channel_mean_uv"] < 1e-9
    assert numbers["site_correlation"][0] > 0.5 > numbers["site_correlation"][1]   # shared signal, removed by CAR (A28)
    assert all(1.0 <= sd_uv <= 100.0 for sd_uv in numbers["eeg_sd_uv"])
    assert abs(numbers["eeg_mu_change_db"]) <= 1.0
    assert abs(numbers["emg_100hz_change_db"]) <= 1.0
    assert 15.0 <= numbers["delay_ms"]["EEG"] <= 45.0   # A36: about 30 ms at 10 Hz
    assert 0.0 <= numbers["delay_ms"]["EMG"] <= 5.0     # A36: about 1 ms at 100 Hz
