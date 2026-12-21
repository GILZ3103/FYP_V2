"""Unit tests for source_code/datasets/simulator/eeg_simulator.py (REQ-M1-04; A28, A8).

C3 mu/beta power must drop >= 30 % below rest during movement, flexion and extension must
differ in their 16-site ERD pattern, and ERD must deepen with fatigue. Band power is
computed here in the test (EEG processing is not built in M1).
"""

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from source_code.common.config_loader import load_session_config
from source_code.datasets.simulator.eeg_simulator import _erd_rhythm_gain, simulate_eeg
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, phase_index_at_times
from source_code.datasets.simulator.simulate_session import build_protocol_timeline
from source_code.datasets.simulator.simulator_config import load_simulator_config

TEST_SEED = 31
SHORT_PROTOCOL_OVERRIDES = {
    "baseline_rest_duration_s": 10,
    "calibration_trial_count": 30,
    "recovery_rest_durations_min": [0.1],
    "recovery_test_set_repetition_count": 2,
}


@pytest.fixture(scope="module")
def simulated_eeg():
    """Dict with EEG, per-sample movement label, set bounds and configs for a short protocol."""
    session_config = dict(load_session_config(), **SHORT_PROTOCOL_OVERRIDES)
    simulator_config = load_simulator_config()
    random_generator = np.random.default_rng(TEST_SEED)
    protocol_phases, markers = build_protocol_timeline(session_config, simulator_config, random_generator)
    eeg_sampling_rate_hz = session_config["eeg_sampling_rate_hz"]
    sample_count = round((protocol_phases[-1].start_s + protocol_phases[-1].duration_s) * eeg_sampling_rate_hz)
    eeg_uv = simulate_eeg(protocol_phases, sample_count, eeg_sampling_rate_hz, session_config["eeg_channel_names"],
                          simulator_config, random_generator)
    movement_labels = np.array([protocol_phase.movement_label for protocol_phase in protocol_phases])
    sample_time_s = np.arange(sample_count) / eeg_sampling_rate_hz
    return {
        "eeg_uv": eeg_uv,
        "sample_time_s": sample_time_s,
        "movement_per_sample": movement_labels[phase_index_at_times(protocol_phases, sample_time_s)],
        "markers": markers,
        "session_config": session_config,
        "simulator_config": simulator_config,
    }


def mu_beta_power_uv2(simulated_eeg):
    """Per-sample mu + beta power (µV²) on every channel: zero-phase band-pass per band, squared, summed."""
    simulator_config = simulated_eeg["simulator_config"]
    sampling_rate_hz = simulated_eeg["session_config"]["eeg_sampling_rate_hz"]
    band_power_uv2 = np.zeros_like(simulated_eeg["eeg_uv"])
    for band_key in ("mu_rhythm_band_freq_hz", "beta_rhythm_band_freq_hz"):
        band_pass_sos = butter(4, simulator_config[band_key], btype="bandpass", fs=sampling_rate_hz, output="sos")
        band_power_uv2 += sosfiltfilt(band_pass_sos, simulated_eeg["eeg_uv"], axis=1) ** 2
    return band_power_uv2


def erd_fraction_per_site(simulated_eeg, movement_label, sample_mask=None):
    """ERD = (P_rest - P_move) / P_rest per channel for one movement class (optionally within sample_mask)."""
    band_power_uv2 = mu_beta_power_uv2(simulated_eeg)
    movement_per_sample = simulated_eeg["movement_per_sample"]
    in_movement = movement_per_sample == movement_label
    if sample_mask is not None:
        in_movement &= sample_mask
    rest_power_uv2 = band_power_uv2[:, movement_per_sample == "rest"].mean(axis=1)
    return (rest_power_uv2 - band_power_uv2[:, in_movement].mean(axis=1)) / rest_power_uv2


def test_c3_mu_beta_power_drops_at_least_30_percent(simulated_eeg):
    """REQ-M1-04: C3 mu/beta power during flexion and during extension is >= 30 % below rest."""
    c3_idx = simulated_eeg["session_config"]["eeg_channel_names"].index("C3")
    for movement_label in ("flexion", "extension"):
        assert erd_fraction_per_site(simulated_eeg, movement_label)[c3_idx] >= 0.30


def test_flexion_and_extension_erd_patterns_differ(simulated_eeg):
    """REQ-M1-04, A28: the 16-site ERD vectors of flexion and extension correlate clearly below 1 (< 0.9)."""
    flexion_erd = erd_fraction_per_site(simulated_eeg, "flexion")
    extension_erd = erd_fraction_per_site(simulated_eeg, "extension")
    assert np.corrcoef(flexion_erd, extension_erd)[0, 1] < 0.9


def test_erd_deepens_with_fatigue(simulated_eeg):
    """REQ-M1-04, A8: C3 flexion ERD in the last fatigue set is deeper than in the first."""
    c3_idx = simulated_eeg["session_config"]["eeg_channel_names"].index("C3")
    first_recovery_s = next(marker.time_s for marker in simulated_eeg["markers"]
                            if marker.label == "recovery_rest_start")
    set_bounds_s = [(start_marker.time_s, end_marker.time_s) for start_marker, end_marker in zip(
        [marker for marker in simulated_eeg["markers"] if marker.label == "set_start"],
        [marker for marker in simulated_eeg["markers"] if marker.label == "set_end"], strict=True)
        if end_marker.time_s <= first_recovery_s]
    sample_time_s = simulated_eeg["sample_time_s"]
    set_erd = [erd_fraction_per_site(simulated_eeg, "flexion",
                                     (sample_time_s >= start_s) & (sample_time_s < end_s))[c3_idx]
               for start_s, end_s in (set_bounds_s[0], set_bounds_s[-1])]
    assert set_erd[1] > set_erd[0]


def test_weights_are_looked_up_by_site_name(simulated_eeg):
    """A25: reversing the channel-name order reverses the ERD gain rows (sites found by name, never by index)."""
    session_config, simulator_config = simulated_eeg["session_config"], simulated_eeg["simulator_config"]
    flexion_phase = [ProtocolPhase(0.0, 1.0, "flexion", False)]
    forward_names = session_config["eeg_channel_names"]
    forward_gain = _erd_rhythm_gain(flexion_phase, 500, 500, forward_names, simulator_config)
    reversed_gain = _erd_rhythm_gain(flexion_phase, 500, 500, list(reversed(forward_names)), simulator_config)
    assert np.array_equal(reversed_gain, forward_gain[::-1])
    c3_idx = forward_names.index("C3")
    c3_flexion_weight = simulator_config["erd_spatial_weights_flexion"]["C3"]
    expected_c3_gain = 1 - c3_flexion_weight * simulator_config["erd_depth_fraction"]
    assert np.allclose(forward_gain[c3_idx], expected_c3_gain)
