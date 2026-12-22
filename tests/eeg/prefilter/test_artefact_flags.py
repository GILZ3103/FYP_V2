"""Unit tests for source_code/eeg/prefilter/artefact_flags.py (REQ-M2-07 window-level; Flow 7.3, stage 5)."""

import numpy as np
import pytest

from source_code.common.config_loader import load_session_config
from source_code.eeg.prefilter.artefact_flags import flag_eeg_artefact_windows

SAMPLING_RATE_HZ = 500
WINDOW_SAMPLES = 250


@pytest.fixture
def session_config():
    return load_session_config()


@pytest.fixture
def clean_windows_uv():
    """(3, 16, 250) Gaussian noise, SD 5 µV, seeded."""
    return np.random.default_rng(0).normal(0, 5, (3, 16, WINDOW_SAMPLES))


def channel_index(session_config, channel_name):
    return session_config["eeg_channel_names"].index(channel_name)


def test_blink_over_threshold_is_flagged(session_config, clean_windows_uv):
    """REQ-M2-07: a 150 µV, 0.25 s half-sine on FC3 flags only window 1 and only (1, FC3)."""
    fc3_index = channel_index(session_config, "FC3")
    blink_samples = SAMPLING_RATE_HZ // 4
    clean_windows_uv[1, fc3_index, :blink_samples] += 150 * np.sin(np.pi * np.arange(blink_samples) / blink_samples)
    flags = flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv, session_config)
    assert flags.window_is_flagged.tolist() == [False, True, False]
    expected_mask = np.zeros((3, 16), dtype=bool)
    expected_mask[1, fc3_index] = True
    assert (flags.amplitude_channel_mask == expected_mask).all()


def test_flat_channel_is_flagged(session_config, clean_windows_uv):
    """REQ-M2-07: CP4 held at 3 µV in window 2 is flat and flags window 2."""
    cp4_index = channel_index(session_config, "CP4")
    clean_windows_uv[2, cp4_index, :] = 3.0
    flags = flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv, session_config)
    assert flags.flat_channel_mask[2, cp4_index]
    assert flags.flat_channel_mask.sum() == 1
    assert flags.window_is_flagged.tolist() == [False, False, True]


def test_clean_window_not_flagged(session_config, clean_windows_uv):
    """REQ-M2-07: clean windows trip no rule."""
    flags = flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv, session_config)
    assert not flags.flat_channel_mask.any()
    assert not flags.amplitude_channel_mask.any()
    assert not flags.window_is_flagged.any()


def test_thresholds_are_strict(session_config, clean_windows_uv):
    """REQ-M2-07: a peak of exactly 100 µV and a SD of exactly 0.5 µV are not flagged."""
    c3_index = channel_index(session_config, "C3")
    clean_windows_uv[0, c3_index, 0] = 100.0
    clean_windows_uv[0, c3_index, 1] = 0.0
    cz_index = channel_index(session_config, "Cz")
    clean_windows_uv[1, cz_index, :] = 0.5 * np.where(np.arange(WINDOW_SAMPLES) % 2 == 0, 1, -1)
    flags = flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv, session_config)
    assert not flags.amplitude_channel_mask[0, c3_index]
    assert not flags.flat_channel_mask[1, cz_index]


def test_thresholds_come_from_config(session_config, clean_windows_uv):
    """REQ-M2-07: lowering eeg_artefact_amplitude_uv to 10 flags the clean window."""
    strict_config = dict(session_config, eeg_artefact_amplitude_uv=10)
    flags = flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv, strict_config)
    assert flags.window_is_flagged.any()


def test_flag_inputs_must_match(session_config, clean_windows_uv):
    """REQ-M2-07: different shapes (or non-3-D input) raise ValueError."""
    with pytest.raises(ValueError):
        flag_eeg_artefact_windows(clean_windows_uv, clean_windows_uv[:2], session_config)
    with pytest.raises(ValueError):
        flag_eeg_artefact_windows(clean_windows_uv[0], clean_windows_uv[0], session_config)
