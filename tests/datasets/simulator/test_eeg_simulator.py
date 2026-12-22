"""Unit tests for source_code/datasets/simulator/eeg_simulator.py (REQ-M1-04; A28, A8, A20).

Simulated people differ as real people do, so a single person may show almost no drop. The size of the drop is
therefore checked over many people, and the effect of fatigue against the same person without it.
"""

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from source_code.common.config_loader import load_session_config
from source_code.datasets.simulator.eeg_simulator import LEVEL_BIN_S, rhythm_power_gain, simulate_eeg
from source_code.datasets.simulator.fatigue_curve import ProtocolPhase
from source_code.datasets.simulator.fit_simulator_model import biomed_like_protocol
from source_code.datasets.simulator.simulator_config import load_simulator_config
from source_code.datasets.simulator.simulator_model import draw_person_mix, load_simulator_model

CONFIG = load_simulator_config()
MODEL = load_simulator_model(CONFIG["simulator_model_file"])
SITE_NAMES = load_session_config()["eeg_channel_names"]
FATIGUE_BLOCK = [ProtocolPhase(0.0, 10.0, "rest", False)] + [
    ProtocolPhase(10.0 + repetition, 1.0, ("flexion", "extension")[repetition % 2], True) for repetition in range(160)]


def power_gain(phases, duration_s, band_name, seed, **config_changes):
    """rhythm_power_gain of the person drawn by this seed."""
    rng = np.random.default_rng(seed)
    person_mix = draw_person_mix(len(MODEL["biomed_people"]), rng)
    return rhythm_power_gain(phases, duration_s, band_name, person_mix, dict(CONFIG, **config_changes), rng)


@pytest.fixture(scope="module")
def two_minutes_eeg():
    """120 s of one person at 500 Hz with Biomed_SPC timing."""
    rng = np.random.default_rng(3)
    phases, _, _ = biomed_like_protocol(rng, 20)
    return simulate_eeg(phases, 60000, 500, SITE_NAMES, CONFIG, rng)


@pytest.mark.parametrize("band_name", ["mu", "beta"])
def test_typical_person_shows_a_drop_and_people_differ(band_name):
    """REQ-M1-04: median person 10-60 % below the level before the cue; people spread by more than 10 points."""
    drops = []
    for seed in range(60):
        phases, cues, duration_s = biomed_like_protocol(np.random.default_rng(seed), 40)
        gain = power_gain(phases, duration_s, band_name, seed).mean(axis=0)
        window = lambda start_s, end_s: np.mean([gain[round((cue + start_s) / LEVEL_BIN_S):  # noqa: E731
                                                      round((cue + end_s) / LEVEL_BIN_S)].mean() for cue in cues["flexion"]])
        drops.append(100 * (window(0.5, 2.5) / window(-1.5, -0.25) - 1))
    assert -60 < np.median(drops) < -10
    assert np.std(drops) > 10


@pytest.mark.parametrize("band_name", ["mu", "beta"])
def test_erd_deepens_with_fatigue(band_name):
    """A8: same person, same random draws: fatigue never raises the level, and lowers it more late in the block."""
    rested = power_gain(FATIGUE_BLOCK, 170, band_name, 5, erd_fatigue_gain=0.0)
    tired = power_gain(FATIGUE_BLOCK, 170, band_name, 5)
    ratio = tired / rested
    assert np.all(ratio <= 1 + 1e-9)
    assert ratio[:, -100:].mean() < ratio[:, 50:150].mean() < 1


def test_average_power_matches_the_measured_person():
    """A28: with the timing of the real recordings, the rhythm level averages to 1 (= the measured power)."""
    averages = []
    for seed in range(40):
        phases, _, duration_s = biomed_like_protocol(np.random.default_rng(seed))
        averages.append(power_gain(phases, duration_s, "mu", seed).mean())
    assert np.mean(averages) == pytest.approx(1.0, abs=0.1)


def test_neighbouring_sites_share_signal(two_minutes_eeg):
    """A28: neighbouring sites correlate clearly (real people 0.89-0.96); the old simulator gave 0."""
    filtered = sosfiltfilt(butter(4, (4, 40), btype="bandpass", fs=500, output="sos"), two_minutes_eeg, axis=1)
    correlation = np.corrcoef(filtered)
    pairs = [("C3", "C1"), ("C1", "Cz"), ("Cz", "C2"), ("C2", "C4"), ("FC3", "C3"), ("C3", "CP3"), ("C5", "C3")]
    assert np.median([correlation[SITE_NAMES.index(a), SITE_NAMES.index(b)] for a, b in pairs]) > 0.8


def test_layout_and_level_are_plausible(two_minutes_eeg):
    """REQ-M1-04: 16 finite rows with an SD inside the 1-100 µV range that M2 expects."""
    assert two_minutes_eeg.shape == (16, 60000) and np.all(np.isfinite(two_minutes_eeg))
    assert np.all((two_minutes_eeg.std(axis=1) > 1) & (two_minutes_eeg.std(axis=1) < 100))


def test_sites_are_looked_up_by_name():
    """A25: reversing the channel-name order reverses the rows and changes nothing else."""
    phases = [ProtocolPhase(0.0, 5.0, "rest", False), ProtocolPhase(5.0, 3.0, "flexion", False)]
    forward, reverse = (simulate_eeg(phases, 4000, 500, names, CONFIG, np.random.default_rng(2))
                        for names in (SITE_NAMES, SITE_NAMES[::-1]))
    assert np.array_equal(reverse, forward[::-1])
