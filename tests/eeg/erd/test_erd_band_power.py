"""ERD band power tests (REQ-M4-08)."""

import numpy as np
import pytest

from source_code.common.config_loader import load_session_config
from source_code.eeg.erd.erd_band_power import compute_erd_band_power, compute_erd_ratio

SESSION_CONFIG = load_session_config()
C3_ROW = SESSION_CONFIG["eeg_channel_names"].index("C3")


def windows_with_c3_power(scale):
    """Twenty 1 s windows: a 12 Hz, 10 µV sine with light noise at C3, its power multiplied by scale."""
    random_generator = np.random.default_rng(0)
    time_s = np.arange(500) / 500
    windows_uv = random_generator.normal(0.0, 1.0, (20, 16, 500))
    windows_uv[:, C3_ROW] = np.sqrt(scale) * (10 * np.sin(2 * np.pi * 12 * time_s) + windows_uv[:, C3_ROW])
    return windows_uv


@pytest.mark.parametrize("scale, expected", [(0.5, 0.50), (1.5, -0.50)])
def test_known_power_change(scale, expected):
    """REQ-M4-08: a 50 % power drop at C3 gives 0.50 ± 0.02; a power rise gives a negative value."""
    rest = compute_erd_band_power(windows_with_c3_power(1.0), SESSION_CONFIG)
    move = compute_erd_band_power(windows_with_c3_power(scale), SESSION_CONFIG)
    assert compute_erd_ratio(move.mean(), rest) == pytest.approx(expected, abs=0.02)


def test_band_power_of_a_sine_is_in_uv_squared():
    """REQ-M4-08: a 10 µV sine inside 8-30 Hz holds 50 µV²."""
    windows_uv = np.zeros((1, 16, 500))
    windows_uv[0, C3_ROW] = 10 * np.sin(2 * np.pi * 15.625 * np.arange(500) / 500)
    assert compute_erd_band_power(windows_uv, SESSION_CONFIG)[0] == pytest.approx(50.0, rel=0.02)


def test_newest_samples_of_the_window_count():
    """REQ-M4-08: activity only in the last 0.2 s of a 1 s window still raises the band power."""
    windows_uv = np.zeros((1, 16, 500))
    windows_uv[0, C3_ROW, 400:] = 10 * np.sin(2 * np.pi * 15 * np.arange(100) / 500)
    assert compute_erd_band_power(windows_uv, SESSION_CONFIG)[0] > 1.0


@pytest.mark.parametrize("rest_powers", [[0.0, 0.0], [np.nan], []])
def test_bad_rest_power_is_rejected(rest_powers):
    """REQ-M4-08: rest power that is not a positive number raises."""
    with pytest.raises(ValueError):
        compute_erd_ratio(1.0, rest_powers)
