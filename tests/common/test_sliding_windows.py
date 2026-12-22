"""Unit tests for source_code/common/sliding_windows.py (REQ-M2-04). Ramp signal: value = sample index."""

import numpy as np
import pytest

from source_code.common.sliding_windows import cut_sliding_windows


def ramp_signal(sampling_rate_hz, duration_s, channel_count=2):
    return np.tile(np.arange(int(duration_s * sampling_rate_hz), dtype=np.float64), (channel_count, 1))


@pytest.mark.parametrize(
    "sampling_rate_hz, window_length_s, step_s, expected_count, expected_samples, expected_steps",
    [
        (1000, 0.25, 0.125, 79, 250, {125}), (2000, 0.25, 0.125, 79, 500, {250}),
        (500, 0.5, 0.125, 77, 250, {62, 63}), (250, 0.5, 0.125, 77, 125, {31, 32}),
        (500, 1.0, 0.5, 19, 500, {250}), (1000, 1.0, 0.5, 19, 1000, {500}),
    ],
)
def test_window_count_and_overlap(sampling_rate_hz, window_length_s, step_s, expected_count,
                                  expected_samples, expected_steps):
    result = cut_sliding_windows(ramp_signal(sampling_rate_hz, 10), sampling_rate_hz, window_length_s, step_s)
    assert result.windows_uv.shape == (expected_count, 2, expected_samples)
    # Ramp: window contents are the sample indices [end - n, end).
    for window, end_index in zip(result.windows_uv, result.window_end_sample_indices):
        np.testing.assert_array_equal(window[0], np.arange(end_index - expected_samples, end_index))
    steps = np.diff(result.window_end_sample_indices)
    assert set(steps) == expected_steps
    assert steps.mean() == step_s * sampling_rate_hz


@pytest.mark.parametrize("eeg_rate_hz", [500, 250])
@pytest.mark.parametrize("emg_rate_hz", [1000, 2000])
def test_eeg_emg_end_times_align(eeg_rate_hz, emg_rate_hz):
    eeg = cut_sliding_windows(ramp_signal(eeg_rate_hz, 10), eeg_rate_hz, 0.5, 0.125)
    emg = cut_sliding_windows(ramp_signal(emg_rate_hz, 10), emg_rate_hz, 0.25, 0.125)
    assert len(eeg.window_end_times_s) == 77 and len(emg.window_end_times_s) == 79
    # Equal k: EEG windows start at k = 4, EMG at k = 2, so pair the shared k values.
    shared_eeg = eeg.window_end_sample_indices
    shared_emg = emg.window_end_sample_indices[2:]
    assert len(shared_emg) == 77
    skew_s = np.abs(shared_eeg / eeg_rate_hz - shared_emg / emg_rate_hz)
    assert np.all(skew_s <= 0.5 / eeg_rate_hz + 1e-12)


def test_short_signal_returns_no_windows():
    result = cut_sliding_windows(ramp_signal(500, 0.4, 3), 500, 0.5, 0.125)
    assert result.windows_uv.shape == (0, 3, 250)


def test_start_offset_shifts_grid():
    result = cut_sliding_windows(ramp_signal(500, 10), 500, 0.5, 0.125, signal_start_time_s=0.06)
    assert result.window_end_times_s[0] == pytest.approx(0.625)
    assert result.window_end_sample_indices[0] == 283
