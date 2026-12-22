"""Unit tests for source_code/common/bandpass_filter.py (REQ-M2-03, filter part). Synthetic signals; development check."""

import numpy as np
import pytest
from scipy.signal import hilbert

from source_code.common.bandpass_filter import (
    bandpass_filter_causal,
    bandpass_filter_zero_phase,
    causal_group_delay_s,
    design_bandpass_sos,
)
from source_code.common.notch_filter import design_notch_sos, notch_filter_causal, notch_filter_zero_phase

BAND_CASES = [
    ([4, 40], 10, 250), ([4, 40], 10, 500), ([20, 450], 100, 1000), ([20, 450], 100, 2000),
]


@pytest.mark.parametrize("band_freq_hz, sine_freq_hz, sampling_rate_hz", BAND_CASES)
@pytest.mark.parametrize("mode", ["zero_phase", "causal"])
def test_bandpass_keeps_in_band_sine(band_freq_hz, sine_freq_hz, sampling_rate_hz, mode):
    time_s = np.arange(10 * sampling_rate_hz) / sampling_rate_hz
    signal_uv = np.tile(50 * np.sin(2 * np.pi * sine_freq_hz * time_s), (2, 1))
    if mode == "zero_phase":
        filtered_uv = bandpass_filter_zero_phase(signal_uv, sampling_rate_hz, band_freq_hz, 4)
    else:
        filtered_uv, _ = bandpass_filter_causal(signal_uv, sampling_rate_hz, band_freq_hz, 4)
    steady = slice(2 * sampling_rate_hz, 8 * sampling_rate_hz)
    gain = np.sqrt(np.mean(filtered_uv[:, steady] ** 2)) / np.sqrt(np.mean(signal_uv[:, steady] ** 2))
    assert abs(20 * np.log10(gain)) <= 1


def test_bandpass_rejects_upper_edge_at_or_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        design_bandpass_sos([20, 450], 4, 900)
    with pytest.raises(ValueError, match="Nyquist"):
        design_bandpass_sos([20, 500], 4, 1000)
    with pytest.raises(ValueError):
        design_bandpass_sos([0, 40], 4, 500)
    with pytest.raises(ValueError):
        design_bandpass_sos([40, 4], 4, 500)


def test_bandpass_chunked_equals_one_pass():
    rng = np.random.default_rng(0)
    signal_uv = rng.normal(0, 10, (16, 5000)) + 300
    one_pass_uv, _ = bandpass_filter_causal(signal_uv, 500, [4, 40], 4)
    pieces, states, start = [], None, 0
    for chunk_size in [1, 7, 62, 63, 500, 5000 - 633]:
        piece_uv, states = bandpass_filter_causal(
            signal_uv[:, start:start + chunk_size], 500, [4, 40], 4, states
        )
        pieces.append(piece_uv)
        start += chunk_size
    np.testing.assert_allclose(np.concatenate(pieces, axis=1), one_pass_uv, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    "band_freq_hz, carrier_freq_hz, envelope_sd_s, sampling_rate_hz",
    [([4, 40], 10, 0.2, 500), ([4, 40], 10, 0.2, 250),
     ([20, 450], 100, 0.05, 1000), ([20, 450], 100, 0.05, 2000)],
)
def test_causal_delay_measured(band_freq_hz, carrier_freq_hz, envelope_sd_s, sampling_rate_hz):
    time_s = np.arange(4 * sampling_rate_hz) / sampling_rate_hz
    burst_uv = 50 * np.exp(-0.5 * ((time_s - 2.0) / envelope_sd_s) ** 2) * np.sin(2 * np.pi * carrier_freq_hz * time_s)
    signal_uv = np.zeros((2, time_s.size))
    signal_uv[0] = burst_uv  # tone burst on ONE channel
    notch_hz, notch_q = 50.0, 30.0

    zero_phase_uv = bandpass_filter_zero_phase(
        notch_filter_zero_phase(signal_uv, sampling_rate_hz, notch_hz, notch_q), sampling_rate_hz, band_freq_hz, 4
    )
    causal_uv, _ = notch_filter_causal(signal_uv, sampling_rate_hz, notch_hz, notch_q)
    causal_uv, _ = bandpass_filter_causal(causal_uv, sampling_rate_hz, band_freq_hz, 4)

    input_peak = np.argmax(np.abs(hilbert(signal_uv[0])))
    zero_phase_peak = np.argmax(np.abs(hilbert(zero_phase_uv[0])))
    causal_peak = np.argmax(np.abs(hilbert(causal_uv[0])))
    measured_delay_s = (causal_peak - zero_phase_peak) / sampling_rate_hz
    expected_delay_s = (
        causal_group_delay_s(design_notch_sos(notch_hz, notch_q, sampling_rate_hz), carrier_freq_hz, sampling_rate_hz)
        + causal_group_delay_s(design_bandpass_sos(band_freq_hz, 4, sampling_rate_hz), carrier_freq_hz, sampling_rate_hz)
    )
    print(f"fs {sampling_rate_hz} Hz: measured {measured_delay_s * 1000:.2f} ms, expected {expected_delay_s * 1000:.2f} ms")
    tolerance_s = max(2 / sampling_rate_hz, 0.1 * expected_delay_s)
    assert abs(measured_delay_s - expected_delay_s) <= tolerance_s
    assert abs(zero_phase_peak - input_peak) <= 1
