"""Unit tests for source_code/emg/prefilter/emg_prefilter.py (REQ-M2-03, -04, -08; Flow 7.5, stages 3-4)."""

import numpy as np
import pytest

from source_code.common.config_loader import ConfigValidationError, load_session_config
from source_code.emg.prefilter.emg_prefilter import (
    filter_emg_chunk, filter_emg_recording, prefilter_emg_windows,
)

SESSION_CONFIG = load_session_config()
FILTER_CASES = [(rate_hz, mode) for rate_hz in (1000, 2000) for mode in ("zero_phase", "causal")]


def run_chain(emg_uv, sampling_rate_hz, mode):
    if mode == "zero_phase":
        return filter_emg_recording(emg_uv, sampling_rate_hz, SESSION_CONFIG)
    return filter_emg_chunk(emg_uv, sampling_rate_hz, SESSION_CONFIG)[0]


def sine_ratio_db(sine_freq_hz, sampling_rate_hz, mode):
    time_s = np.arange(10 * sampling_rate_hz) / sampling_rate_hz
    sine_uv = np.tile(100 * np.sin(2 * np.pi * sine_freq_hz * time_s), (2, 1))
    kept = slice(2 * sampling_rate_hz, 8 * sampling_rate_hz)
    output_rms = np.sqrt(np.mean(run_chain(sine_uv, sampling_rate_hz, mode)[:, kept] ** 2))
    input_rms = np.sqrt(np.mean(sine_uv[:, kept] ** 2))
    return 20 * np.log10(output_rms / input_rms)


@pytest.mark.parametrize("sampling_rate_hz, mode", FILTER_CASES)
def test_emg_chain_attenuates_50hz(sampling_rate_hz, mode):
    """REQ-M2-03: mains 50 Hz drops by at least 30 dB."""
    assert sine_ratio_db(50, sampling_rate_hz, mode) <= -30


@pytest.mark.parametrize("sampling_rate_hz, mode", FILTER_CASES)
def test_emg_chain_keeps_100hz(sampling_rate_hz, mode):
    """REQ-M2-03: a 100 Hz in-band sine keeps its level within 1 dB."""
    assert abs(sine_ratio_db(100, sampling_rate_hz, mode)) <= 1


@pytest.mark.parametrize("sampling_rate_hz", [500, 999])
def test_emg_rejects_rate_below_minimum(sampling_rate_hz):
    """REQ-M2-08: rates under 1000 Hz stop both entry points; 1000 Hz is accepted."""
    emg_uv = np.zeros((2, 3000))
    with pytest.raises(ConfigValidationError):
        filter_emg_recording(emg_uv, sampling_rate_hz, SESSION_CONFIG)
    with pytest.raises(ConfigValidationError):
        filter_emg_chunk(emg_uv, sampling_rate_hz, SESSION_CONFIG)
    assert filter_emg_recording(emg_uv, 1000, SESSION_CONFIG).shape == (2, 3000)


def test_emg_chunk_chain_equals_one_pass():
    """REQ-M2-03: irregular chunks with carried state match one pass."""
    emg_uv = np.random.default_rng(0).normal(0, 50, (2, 10000))
    whole_uv, _ = filter_emg_chunk(emg_uv, 1000, SESSION_CONFIG)
    chain_state, pieces, start = None, [], 0
    for size in [1, 7, 125, 126, 1000, 10000 - 1259]:
        piece_uv, chain_state = filter_emg_chunk(emg_uv[:, start:start + size], 1000, SESSION_CONFIG, chain_state)
        pieces.append(piece_uv)
        start += size
    np.testing.assert_allclose(np.concatenate(pieces, axis=1), whole_uv, atol=1e-9)


def test_emg_windows_decoder_and_fatigue():
    """REQ-M2-04: 10 s at 1000 Hz gives 79 x 250 decoder and 19 x 1000 fatigue windows."""
    emg_uv = np.random.default_rng(1).normal(0, 50, (2, 10000))
    decoder = prefilter_emg_windows(emg_uv, 1000, SESSION_CONFIG, "decoder")
    fatigue = prefilter_emg_windows(emg_uv, 1000, SESSION_CONFIG, "fatigue")
    assert decoder.windows_uv.shape == (79, 2, 250)
    assert fatigue.windows_uv.shape == (19, 2, 1000)
    with pytest.raises(ValueError):
        prefilter_emg_windows(emg_uv, 1000, SESSION_CONFIG, "other")


def test_emg_single_muscle_supported():
    """REQ-M2-03: biceps-only (1 x N) input runs through."""
    emg_uv = np.random.default_rng(2).normal(0, 50, (1, 5000))
    assert prefilter_emg_windows(emg_uv, 1000, SESSION_CONFIG).windows_uv.shape[1] == 1
