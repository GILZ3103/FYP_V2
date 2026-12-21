"""Unit tests for source_code/datasets/simulator/emg_simulator.py (REQ-M1-03; A27).

Over a fatigue block, per-repetition biceps MDF must fall and RMS must rise with the true F.
MDF is computed here in the test with scipy.signal.welch (EMG processing is not built in M1).
"""

import numpy as np
import pytest
from scipy.signal import welch
from scipy.stats import spearmanr

from source_code.common.config_loader import load_session_config
from source_code.datasets.simulator.emg_simulator import (
    SIMULATED_EMG_CHANNEL_NAMES,
    band_limited_noise_unit_rms,
    simulate_emg,
)
from source_code.datasets.simulator.fatigue_curve import simulate_fatigue_curve
from source_code.datasets.simulator.simulate_session import build_protocol_timeline
from source_code.datasets.simulator.simulator_config import load_simulator_config

TEST_SEED = 21
SHORT_PROTOCOL_OVERRIDES = {
    "baseline_rest_duration_s": 2,
    "calibration_trial_count": 6,
    "recovery_rest_durations_min": [0.1],
    "recovery_test_set_repetition_count": 2,
}


@pytest.fixture(scope="module")
def simulated_emg():
    """(protocol_phases, markers, emg_uv, rate_hz, session_config, simulator_config) for a short protocol."""
    session_config = dict(load_session_config(), **SHORT_PROTOCOL_OVERRIDES)
    simulator_config = load_simulator_config()
    random_generator = np.random.default_rng(TEST_SEED)
    protocol_phases, markers = build_protocol_timeline(session_config, simulator_config, random_generator)
    emg_sampling_rate_hz = session_config["emg_sampling_rate_hz"]
    session_end_s = protocol_phases[-1].start_s + protocol_phases[-1].duration_s
    emg_uv = simulate_emg(protocol_phases, round(session_end_s * emg_sampling_rate_hz), emg_sampling_rate_hz,
                          simulator_config, random_generator)
    return protocol_phases, markers, emg_uv, emg_sampling_rate_hz, session_config, simulator_config


def phase_samples(protocol_phase, sampling_rate_hz):
    """Slice of the samples inside one phase."""
    return slice(round(protocol_phase.start_s * sampling_rate_hz),
                 round((protocol_phase.start_s + protocol_phase.duration_s) * sampling_rate_hz))


def median_frequency_hz(signal_uv, sampling_rate_hz, segment_length_samples):
    """Median frequency of a Welch power spectrum (test-side reference)."""
    freq_hz, power_density = welch(signal_uv, fs=sampling_rate_hz, nperseg=segment_length_samples)
    cumulative_power = np.cumsum(power_density)
    return freq_hz[np.searchsorted(cumulative_power, cumulative_power[-1] / 2)]


def fatigue_block_repetition_features(simulated_emg):
    """Per loaded flexion phase of the fatigue block: (biceps MDF Hz, biceps RMS µV, mean true F)."""
    protocol_phases, markers, emg_uv, emg_sampling_rate_hz, session_config, simulator_config = simulated_emg
    biceps_idx = SIMULATED_EMG_CHANNEL_NAMES.index("biceps")
    first_recovery_s = next(marker.time_s for marker in markers if marker.label == "recovery_rest_start")
    mdf_hz, rms_uv, fatigue_mean = [], [], []
    for protocol_phase in protocol_phases:
        if protocol_phase.is_loaded and protocol_phase.movement_label == "flexion" \
                and protocol_phase.start_s < first_recovery_s:
            biceps_uv = emg_uv[biceps_idx, phase_samples(protocol_phase, emg_sampling_rate_hz)]
            mdf_hz.append(median_frequency_hz(biceps_uv, emg_sampling_rate_hz,
                                              session_config["welch_segment_length_samples"]))
            rms_uv.append(np.sqrt(np.mean(biceps_uv ** 2)))
            phase_time_s = protocol_phase.start_s + np.arange(len(biceps_uv)) / emg_sampling_rate_hz
            fatigue_mean.append(simulate_fatigue_curve(protocol_phases, phase_time_s, simulator_config).mean())
    return np.array(mdf_hz), np.array(rms_uv), np.array(fatigue_mean)


# REQ-M1-03: simulated EMG carries fatigue.

def test_biceps_mdf_falls_with_fatigue(simulated_emg):
    """REQ-M1-03: Spearman rho(per-repetition biceps MDF, F) < -0.8 over the fatigue block."""
    mdf_hz, _, fatigue_mean = fatigue_block_repetition_features(simulated_emg)
    assert len(mdf_hz) >= 30
    assert spearmanr(mdf_hz, fatigue_mean).statistic < -0.8


def test_biceps_rms_rises_with_fatigue(simulated_emg):
    """REQ-M1-03: Spearman rho(per-repetition biceps RMS, F) > 0.8 over the fatigue block."""
    _, rms_uv, fatigue_mean = fatigue_block_repetition_features(simulated_emg)
    assert spearmanr(rms_uv, fatigue_mean).statistic > 0.8


def test_active_muscle_follows_the_movement(simulated_emg):
    """REQ-M1-03: biceps carries flexion, triceps carries extension; both are near the floor at rest."""
    protocol_phases, _, emg_uv, emg_sampling_rate_hz, _, simulator_config = simulated_emg
    biceps_idx, triceps_idx = (SIMULATED_EMG_CHANNEL_NAMES.index(name) for name in ("biceps", "triceps"))
    for protocol_phase in protocol_phases:
        phase_rms_uv = np.sqrt(np.mean(emg_uv[:, phase_samples(protocol_phase, emg_sampling_rate_hz)] ** 2, axis=1))
        if protocol_phase.movement_label == "flexion":
            assert phase_rms_uv[biceps_idx] > 10 * phase_rms_uv[triceps_idx]
        elif protocol_phase.movement_label == "extension":
            assert phase_rms_uv[triceps_idx] > 10 * phase_rms_uv[biceps_idx]
        else:
            assert np.all(phase_rms_uv < 2 * simulator_config["emg_baseline_rms_uv"])


def test_band_limited_noise_has_unit_rms_and_stays_in_band():
    """Shaping helper: RMS 1 per channel and > 95 % of the Welch power inside the 30-150 Hz band."""
    noise_unit_rms = band_limited_noise_unit_rms(2, 20000, [30, 150], 1000, np.random.default_rng(1))
    assert np.allclose(np.sqrt(np.mean(noise_unit_rms ** 2, axis=1)), 1.0)
    freq_hz, power_density = welch(noise_unit_rms[0], fs=1000, nperseg=256)
    in_band = (freq_hz >= 30) & (freq_hz <= 150)
    assert power_density[in_band].sum() / power_density.sum() > 0.95


def test_band_limited_noise_median_frequency_is_the_band_centre():
    """A27: a flat 30-150 Hz band has its median frequency at 90 Hz (within one 3.9 Hz Welch bin)."""
    noise_unit_rms = band_limited_noise_unit_rms(1, 20000, [30, 150], 1000, np.random.default_rng(2))[0]
    assert median_frequency_hz(noise_unit_rms, 1000, 256) == pytest.approx(90, abs=1000 / 256)


def test_band_without_frequency_bins_is_rejected():
    """A band narrower than the bin spacing raises ValueError instead of returning NaN."""
    with pytest.raises(ValueError, match="no frequency bin"):
        band_limited_noise_unit_rms(1, 10, [101, 102], 1000, np.random.default_rng(0))
