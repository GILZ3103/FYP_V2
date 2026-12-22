"""Unit tests for source_code/eeg/prefilter/common_average_reference.py (REQ-M2-06; Flow 7.3, stage 4)."""

import numpy as np
import pytest

from source_code.eeg.prefilter.common_average_reference import apply_common_average_reference


def test_car_channel_mean_is_zero():
    """REQ-M2-06: after CAR the mean over channels is 0 at every sample, even with large offsets."""
    random_generator = np.random.default_rng(0)
    eeg_uv = random_generator.normal(0, 10, (16, 1000)) + np.linspace(-200, 200, 16)[:, None]
    car_uv = apply_common_average_reference(eeg_uv)
    assert np.abs(car_uv.mean(axis=0)).max() < 1e-9


def test_car_removes_common_signal():
    """REQ-M2-06: a signal identical on all channels vanishes under CAR."""
    random_generator = np.random.default_rng(1)
    noise_uv = random_generator.normal(0, 10, (16, 1000))
    common_uv = 50 * np.sin(2 * np.pi * 10 * np.arange(1000) / 500)
    assert np.allclose(
        apply_common_average_reference(noise_uv + common_uv),
        apply_common_average_reference(noise_uv),
        atol=1e-9,
    )


def test_car_rejects_non_2d():
    """REQ-M2-06: 1-D, single-channel and NaN input raise ValueError."""
    with pytest.raises(ValueError):
        apply_common_average_reference(np.zeros(100))
    with pytest.raises(ValueError):
        apply_common_average_reference(np.zeros((1, 100)))
    nan_eeg_uv = np.zeros((16, 100))
    nan_eeg_uv[3, 5] = np.nan
    with pytest.raises(ValueError):
        apply_common_average_reference(nan_eeg_uv)
