"""Unit tests for source_code/datasets/simulator/emg_simulator.py (REQ-M1-03; A27, A8).

Real muscle levels vary by 28-49 % from trial to trial, about as much as the assumed fatigue rise. The fatigue effect
is therefore checked against the same person and random draws without fatigue, where its size is known exactly.
"""

import numpy as np
import pytest
from scipy.signal import welch

from source_code.datasets.simulator.emg_simulator import (
    LEVEL_BIN_S, SIMULATED_EMG_CHANNEL_NAMES, _fatigued_unit_noise, muscle_log_level, simulate_emg,
)
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase, simulate_fatigue_curve
from source_code.datasets.simulator.fit_simulator_model import biomed_like_protocol
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.datasets.simulator.simulator_model import draw_person_mix, load_simulator_model

CONFIG = load_simulator_config()
MODEL = load_simulator_model(CONFIG["simulator_model_file"])
FATIGUE_BLOCK = [ProtocolPhase(0.0, 10.0, "rest", False)] + [
    ProtocolPhase(10.0 + repetition, 1.0, ("flexion", "extension")[repetition % 2], True) for repetition in range(160)]


def log_level(phases, duration_s, seed, **config_changes):
    """muscle_log_level (biceps, triceps) of the person drawn by this seed."""
    rng = np.random.default_rng(seed)
    mixes = draw_person_mix(len(MODEL["biomed_people"]), rng), draw_person_mix(len(MODEL["kueper_people"]), rng)
    return muscle_log_level(phases, duration_s, *mixes, dict(CONFIG, **config_changes), rng)


def median_frequency_hz(signal_uv):
    """Median frequency of a Welch power spectrum (test-side reference)."""
    freq_hz, power_density = welch(signal_uv, fs=1000, nperseg=1000)
    cumulative_power = np.cumsum(power_density)
    return freq_hz[np.searchsorted(cumulative_power, cumulative_power[-1] / 2)]


# REQ-M1-03: simulated EMG carries a fatigue effect of known size.

@pytest.mark.parametrize("fatigue", [0.0, 0.5, 1.0])
def test_fatigue_lowers_every_frequency_by_the_known_factor(fatigue):
    """REQ-M1-03, A8: median frequency × (1 - mdf_drop_fraction × F) within 1.5 Hz; amplitude unchanged."""
    spectra = MODEL["emg_spectra"].mean(axis=0)
    fresh, tired = (_fatigued_unit_noise(spectra, np.full(100_000, level), 1000, CONFIG, np.random.default_rng(1))
                    for level in (0.0, fatigue))
    expected_factor = 1 - CONFIG["mdf_drop_fraction"] * fatigue
    for fresh_row, tired_row in zip(fresh, tired):
        assert median_frequency_hz(tired_row) == pytest.approx(expected_factor * median_frequency_hz(fresh_row), abs=1.5)
        assert tired_row.std() == pytest.approx(1.0, abs=0.03)


def test_fatigue_raises_the_movement_level_by_the_known_factor():
    """REQ-M1-03, A8: both muscles × (1 + rms_rise_fraction × F) in every repetition; rest unchanged."""
    difference = log_level(FATIGUE_BLOCK, 170, 4) - log_level(FATIGUE_BLOCK, 170, 4, rms_rise_fraction=0.0)
    middle_s = 10.5 + np.arange(160)
    expected = np.log(1 + CONFIG["rms_rise_fraction"] * simulate_fatigue_curve(FATIGUE_BLOCK, middle_s, CONFIG))
    assert np.allclose(difference[:, np.round(middle_s / LEVEL_BIN_S).astype(int)], expected)
    assert np.allclose(difference[:, :round(8 / LEVEL_BIN_S)], 0)


def test_level_is_pulses_of_a_realistic_size():
    """A27: typical flexion level 5-40 µV (Kueper people 6-26), clearly above rest, triceps active in both movements."""
    flexion_uv, times_rest, triceps_ratio = [], [], []
    for seed in range(60):
        phases, cues, duration_s = biomed_like_protocol(np.random.default_rng(seed), 40)
        level_uv = np.exp(log_level(phases, duration_s, seed))
        window = lambda label, start_s, end_s: np.median([  # noqa: E731
            np.sqrt((level_uv[:, round((cue + start_s) / LEVEL_BIN_S):round((cue + end_s) / LEVEL_BIN_S)] ** 2).mean(axis=1))
            for cue in cues[label]], axis=0)
        flexion_uv.append(window("flexion", 0, 3)[0])
        times_rest.append(window("flexion", 0, 3)[0] / window("flexion", -1.5, -0.25)[0])
        triceps_ratio.append(window("flexion", 0, 3)[1] / window("extension", 0, 3)[1])
    assert 5 < np.median(flexion_uv) < 40
    assert np.median(times_rest) > 1.5
    assert 0.5 < np.median(triceps_ratio) < 2.5


def test_channel_order_and_shape():
    """REQ-M1-03: rows are biceps, triceps; one finite value per sample."""
    phases, _, _ = biomed_like_protocol(np.random.default_rng(0), 4)
    emg_uv = simulate_emg(phases, 20_000, 1000, CONFIG, np.random.default_rng(0))
    assert SIMULATED_EMG_CHANNEL_NAMES == ("biceps", "triceps")
    assert emg_uv.shape == (2, 20_000) and np.all(np.isfinite(emg_uv))
