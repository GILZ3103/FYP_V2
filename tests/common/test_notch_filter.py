"""Unit tests for source_code/common/notch_filter.py (REQ-M2-02). Synthetic signals; development check."""

import numpy as np
import pytest

from source_code.common.notch_filter import notch_filter_causal, notch_filter_zero_phase


@pytest.mark.parametrize("sampling_rate_hz", [250, 500, 1000, 2000])
@pytest.mark.parametrize("mode", ["zero_phase", "causal"])
def test_notch_attenuates_50hz_sine(sampling_rate_hz, mode):
    time_s = np.arange(10 * sampling_rate_hz) / sampling_rate_hz
    signal_uv = np.tile(100 * np.sin(2 * np.pi * 50 * time_s), (2, 1))
    if mode == "zero_phase":
        filtered_uv = notch_filter_zero_phase(signal_uv, sampling_rate_hz, 50.0, 30.0)
    else:
        filtered_uv, _ = notch_filter_causal(signal_uv, sampling_rate_hz, 50.0, 30.0)
    steady = slice(2 * sampling_rate_hz, 8 * sampling_rate_hz)
    ratio = np.sqrt(np.mean(filtered_uv[:, steady] ** 2)) / np.sqrt(np.mean(signal_uv[:, steady] ** 2))
    assert 20 * np.log10(ratio) <= -30


def test_notch_chunked_equals_one_pass():
    rng = np.random.default_rng(0)
    signal_uv = rng.normal(0, 10, (16, 5000)) + 300
    one_pass_uv, _ = notch_filter_causal(signal_uv, 500, 50.0, 30.0)
    pieces, states, start = [], None, 0
    for chunk_size in [1, 7, 62, 63, 500, 5000 - 633]:
        piece_uv, states = notch_filter_causal(signal_uv[:, start:start + chunk_size], 500, 50.0, 30.0, states)
        pieces.append(piece_uv)
        start += chunk_size
    np.testing.assert_allclose(np.concatenate(pieces, axis=1), one_pass_uv, rtol=0, atol=1e-9)


def test_notch_rejects_freq_at_or_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        notch_filter_zero_phase(np.zeros((1, 100)), 100, 50.0, 30.0)


def test_notch_rejects_bad_input():
    with pytest.raises(ValueError):
        notch_filter_zero_phase(np.zeros(100), 500, 50.0, 30.0)
    with pytest.raises(ValueError):
        notch_filter_zero_phase(np.full((1, 100), np.nan), 500, 50.0, 30.0)
    with pytest.raises(ValueError):
        notch_filter_zero_phase(np.zeros((1, 100)), 500, 50.0, 0.0)
